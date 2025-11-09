import asyncio
import json
import re
import time
from typing import Dict, List, Optional, Any
from config import LLM_MODEL, API_BASE_URL, TELEMETRY_ENABLED
import requests
import uuid
import httpx
from llm_client import LLMClient, Message
from holos_types import TaskPlan, TaskType, TaskPriority

from a2a.utils import new_agent_text_message, new_task, new_text_artifact
from a2a.types import (
    TaskStatusUpdateEvent,
    TaskStatus,
    TaskState,
    Task,
    FilePart,
    TextPart,
    Message,
    TaskArtifactUpdateEvent,
    Artifact,
)
import os
from datetime import datetime

# Conditional telemetry imports
if TELEMETRY_ENABLED:
    from opentelemetry import trace
    from opentelemetry.trace import Status, StatusCode
    from a2a.utils.telemetry import SpanKind
else:
    # Mock implementations when telemetry is disabled
    trace = None
    Status = None
    StatusCode = None
    SpanKind = None

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.utils import new_agent_text_message
from a2a.client import A2AClient
from a2a.types import (
    GetTaskRequest,
    TaskQueryParams,
    GetTaskSuccessResponse,
    SendMessageRequest,
    SendMessageSuccessResponse,
    JSONRPCErrorResponse,
    TextPart,
    Part,
    Message,
    Role,
    MessageSendParams,
    MessageSendConfiguration,
    TaskStatusUpdateEvent,
    TaskStatus,
    TaskState,
    Task,
)

from sub_agents.sub_tool_calling_agent.tool_calling_agent import SubToolCallingAgent
from sub_agents.sub_tool_selection_agent.tool_selection_agent import SubToolSelectionAgent
from sub_agents.sub_tool_learning_agent.judge_agents.failure_attribution_agent.failure_attribution_agent import FailureAttributionAgent
from data.TaskGraph import TaskDAG
import logging
from holos_sdk.utils import try_convert_to_plan

logger = logging.getLogger(__name__)
from dotenv import load_dotenv

# 加载 .env 文件
load_dotenv()


class RoutingAgent:
    """Routing Agent that orchestrates other specialized agents."""

    def __init__(self):
        # Initialize LLM client
        self.llm_client = LLMClient()

        self.agent_management_base_url = (
            os.getenv("HOLOS_API_Base_URL", "") + "/holos/agents"
        )
        # Initialize agent searcher
        self.tool_selection_agent = SubToolSelectionAgent(agent_management_base_url=self.agent_management_base_url)
        self.tool_calling_agent = SubToolCallingAgent()
        self.tool_learning_agent = FailureAttributionAgent()

        # Initialize shared HTTP client for connection pooling
        self.httpx_client = httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=5.0))
        
    async def process_routing_request_streaming(
        self, 
        context: RequestContext, 
        event_queue, 
        tracer,
    ):
        """Process routing request and directly enqueue all events.
        
        Official input format: Plan data structure from planning agent
        
        Args:
            context: Request context
            event_queue: Event queue for enqueuing events
            tracer: Tracer for tracking
            predefined_agent_urls: Optional list of agent URLs to use for selection
        
        Note: All events are enqueued internally via event_queue, no yield needed.
        """
        
        # 如果提供了预定义的 agent URLs，更新 tool_selection_agent
                    
        # Validate context - ensure required fields are present
        if not context.message or not context.context_id or not context.task_id:
            logger.error(f"Invalid context: message={context.message is not None}, context_id={context.context_id}, task_id={context.task_id}")
            error_message = new_agent_text_message(
                "Error: Invalid context - missing message, context_id or task_id.", 
                context.context_id or "unknown", 
                context.task_id or "unknown"
            )
            logger.info(error_message)
            return
        
        # Type narrowing: after the check above, these are guaranteed to be non-None
        context_id: str = context.context_id
        task_id: str = context.task_id
        
        # Extract Plan from message (official format)
        logger.info(f"""Info from routing_agent/agent_executor.py process_routing_request_streaming(): Context.message is:
                    {context.message}""")
        logger.info(f"""Info from routing_agent/agent_executor.py process_routing_request_streaming(): Context.message.metadata['plan_object'] is
                    {context.message.metadata['plan_object'] if context.message and context.message.metadata else 'No metadata'}""")
        plan = try_convert_to_plan(context.message)
        logger.info(f"""Info from routing_agent/agent_executor.py process_routing_request_streaming(): The converted plan is:
                    {plan}""")

        if plan is None:
            logger.error(f"""Error from routing_agent/agent_executor.py process_routing_request_streaming():
                        No valid Plan found in message metadata.""")
        if hasattr(plan, 'metadata') and plan.metadata:

            predefined_agent_urls = plan.metadata.get("available_agents", [])
            logger.info(f"""Info from routing_agent/agent_executor.py process_routing_request_streaming():
                    Using predefined agent URLs: {predefined_agent_urls}""")
        else:
            predefined_agent_urls = []
            logger.info(f"""Info from routing_agent/agent_executor.py process_routing_request_streaming():
                        No predefined agent URLs found in plan metadata.""")
        
        # NOTE(router-developer): 以下封禁的是部分平台级 agent, 他们不适合被当成 task agent 调用
        predefined_agent_urls = [_url for _url in predefined_agent_urls if _url not in ['http://10.244.12.12:10002', 'http://10.244.12.12:10006', 'http://10.244.12.69:2667']]
        if predefined_agent_urls == []:
            predefined_agent_urls = [
                # General Task Agent
                'https://nat-notebook-inspire.sii.edu.cn/ws-677a4cfa-ac67-494c-b481-e9147a3487a2/project-034ec99f-f57a-4c71-9f7e-1654d2c430c8/user-dc5518ff-a2c5-45ed-a36f-3931cb726d94/vscode/9b87a33b-9112-4cf2-90b9-de6b42e6072a/c8f23942-50b9-4630-ae9a-ce48e66b7281/proxy/10006'
                ]
        self.tool_selection_agent.predefined_agent_urls = predefined_agent_urls
        
        # NOTE(router-developer): 目前需要确保一定能够得到 plan
        
        logger.info(f"Info from routing_agent/agent_executor.py process_routing_request_streaming(): Received Plan input: {plan.goal}")
        # Convert Plan to TaskDAG format
        dag_input = self._convert_plan_to_dag_format(plan)
        logger.info(f"Info from routing_agent/agent_executor.py process_routing_request_streaming(): Converted Plan to DAG format with {len(dag_input)} tasks")


        try:
            # NOTE: TaskDAG 已经根据输入格式做了相应的解析适配了
            current_task_DAG = TaskDAG(dag_input)
            # 创建一个 Task 对象来追踪 DAG 处理过程
            dag_task = new_task(context.message)
            dag_task.id = f"dag_{str(uuid.uuid4())}"
            dag_task.status.message = new_agent_text_message(
                f"Processing TaskDAG with {len(current_task_DAG.graph_nodes)} nodes",
                context_id,
                dag_task.id,
            )

        except Exception as e:
            logger.info(f"Info from routing_agent/agent_executor.py process_routing_request_streaming(): Error creating TaskDAG: {e}")
            raise e

        self.tool_calling_agent.add_context_info(
            task_dag=str(current_task_DAG), task_description=None
        )
        logger.info(f"Info from routing_agent/agent_executor.py process_routing_request_streaming(): {self.tool_calling_agent.task_dag}")
        logger.info(f"Info from routing_agent/agent_executor.py process_routing_request_streaming(): {self.tool_calling_agent.task_description}")
        logger.info(f"Info from routing_agent/agent_executor.py process_routing_request_streaming(): self.tool_calling_agent adding context info done.")

        a2a_task = new_task(context.message)
        a2a_task.id = task_id
        a2a_task.status.message = new_agent_text_message(
            "Your DAG has been created, and the agents are being assigned. Please wait for a moment.",
            context_id,
            a2a_task.id,
        )

        # NOTE(router-developer) (Agent as) Tool Selection
        # TODO(router-developer): Tool Selection Agent 在进行 Agent Selection 的时候, 是否应该考虑到前后节点的输入输出参数匹配问题?

        current_task_DAG = (
            await self.tool_selection_agent.process_and_assign_agents_for_TaskGraph(
                current_task_DAG
            )
        )

        logger.info("Info from routing_agent/agent_executor.py process_routing_request_streaming(): Current Task DAG Successfully created with agents assigned:")
        logger.info("\n" * 5)

        # NOTE(router-developer) 每个节点输入和输出需要包含的信息构造清楚, 相当于在这一步需要去核查分配好的各个节点对应的 agent 的输入和输出之间参数层面是否能够协调匹配.
        current_task_DAG._process_agents_inputs_outputs()
        logger.info(
            "Info from routing_agent/agent_executor.py process_routing_request_streaming(): Current Task DAG Successfully processed agents inputs and outputs:"
        )
        logger.info("\n" * 5)

        # (Agent as) Tool Calling
        # Parameter Construction + Response Generation
        # 流式调用
        # node_results = {}
        # 改造1: 创建一个 Artifact 来收集所有节点的最终结果
        final_report_artifact = Artifact(
            artifact_id=str(uuid.uuid4()),
            name="dag_execution_report",
            description="Consolidated results from all successful DAG nodes.",
            parts=[],
        )

        a2a_task.artifacts = [final_report_artifact]

        debugging_output_demo = ""

        async for update in current_task_DAG.run_dag_fifo_stream(
            routing_agent_input_context_func=self.tool_calling_agent.SubToolCallingAgent_InputContextConstructor_FullDAGInfo,
            routing_agent_a2a_call_task_agent_func=self._call_agent,
            tracer=tracer,
            event_queue=event_queue,  # 传递 event_queue 用于发送 Assignment 事件
            # NOTE(router-developer): 这里控制真实的并发数量
            max_concurrency=3,
        ):
            # 只处理 node_finish 事件中的 TaskArtifactUpdateEvent（与官方对齐）
            if update["type"] == "node_finish":
                data = update["data"]
                node_name = data["node_name"]

                # 如果节点成功，使用 TaskArtifactUpdateEvent 来交付其结果
                if data["success"]:
                    node_result_text = str(data.get("result", ""))

                    # 使用官方 new_text_artifact 辅助函数创建 Artifact（与官方实现对齐）
                    node_result_artifact = new_text_artifact(
                        name="to_plan_response",  # 与官方实现保持一致的 name
                        text=f"got response from dag node {node_name}: {node_result_text}",
                    )
                    debugging_output_demo += f"Node {node_name} executed successfully with result: {node_result_text}\n"

                    artifact_update_event = TaskArtifactUpdateEvent(
                        artifact=node_result_artifact,
                        context_id=context.context_id,
                        task_id=a2a_task.id,
                    )

                    # 发送工件更新事件
                    await event_queue.enqueue_event(artifact_update_event)

                else:
                    error_message = data.get("error", "Unknown error")
                    debugging_output_demo += (
                        f"Node {node_name} failed with error: {error_message}\n"
                    )

        logger.info("Info from routing_agent/agent_executor.py process_routing_request_streaming(): Current Task DAG Successfully executed:")
        logger.info("\n" * 5)

        # NOTE(router-developer): Routing Agent Tool Learning Sub Agent--Judge Agent
        # Convert dag_input to string for judge agent
        problem_description = f"Plan: {plan.goal}\nTasks: {json.dumps(dag_input, ensure_ascii=False, indent=2)}"
        judge_result_json = self.tool_learning_agent.full_analysis(
            problem=problem_description,
            multi_agent_interaction_history=debugging_output_demo,
            all_task_names=[
                node.task_name for node in current_task_DAG.graph_nodes.values()
            ],
        )

        logger.info(f"Info from routing_agent/agent_executor.py process_routing_request_streaming(): judge process done.")

        current_task_DAG.DAG_success = (
            False if judge_result_json["judgment"] == "FAIL" else True
        )

        # TODO(router-developer): post process of taskDAG to clarify the attribution result
        if not current_task_DAG.DAG_success:
            _attribution_analysis = judge_result_json.get(
                "error_attribution_reason", "No attribution analysis available"
            )
            _attribution_task_name = judge_result_json.get("error_task", "Unknown")

            # TODO(router-developer): 这里需要加入 assert 的 try except 逻辑, 确保 attribution task name 在当前 task DAG 中存在.
            if _attribution_task_name not in [
                node.task_name for node in current_task_DAG.graph_nodes.values()
            ]:
                logger.info(
                    f"Info from routing_agent/agent_executor.py process_routing_request_streaming(): [Error]: Attribution task name {_attribution_task_name} not found in current task DAG nodes."
                )
            for node in current_task_DAG.graph_nodes.values():
                if node.task_name == _attribution_task_name:
                    node.judge_agent_error_attribution = _attribution_analysis
                    break

        # debugging_output_demo += "\n\nJudge Agent 评估结果:\n"
        # for _key, _value in judge_result_json.items():
        #     debugging_output_demo += f"{_key}: {_value}\n"

        task_status_update = TaskStatusUpdateEvent(
            context_id=context.context_id,
            task_id=a2a_task.id,
            status=TaskStatus(
                state=TaskState.completed
                if current_task_DAG.DAG_success
                else TaskState.failed,
                message=new_agent_text_message(
                    debugging_output_demo, 
                    context.context_id, 
                    a2a_task.id
                ),
            ),
            final=True,
        )

        # NOTE(router-developer): 成功完成所有调用之后 tracer 更新
        await event_queue.enqueue_event(task_status_update)

        logger.info(
            f"Info from routing_agent/agent_executor.py process_routing_request_streaming(): Routing Agent completed processing with success: {current_task_DAG.DAG_success}"
        )

    def _convert_plan_to_dag_format(self, plan):
        """Convert official Plan data structure to DAG format.
        
        Args:
            plan: Plan object from holos_sdk.types
            
        Returns:
            dict: DAG format compatible with TaskDAG
        """
        from holos_sdk.types import Plan
        
        dag_format = {}
        
        # Generate all plans (root + dependencies) using BFS
        all_plans = self._generate_all_plans_from_plan(plan)
        
        # Convert each plan to a task node
        for plan_id, plan_obj in all_plans.items():
            task_name = plan_id
            
            # Extract dependencies
            depend_task_names = []
            for dep_plan in plan_obj.depend_plans:
                if isinstance(dep_plan, Plan):
                    depend_task_names.append(dep_plan.id)
            
            # Create task node in DAG format
            dag_format[task_name] = {
                "task_description": plan_obj.goal,
                "depend_task_names": depend_task_names,
                "agent": "",  # Let routing agent decide based on task description
                "input": "",
                "output": ""
            }
        
        logger.info(f"Info from routing_agent/agent_executor.py _convert_plan_to_dag_format(): Converted Plan to DAG format: {len(dag_format)} tasks")
        return dag_format
    
    def _generate_all_plans_from_plan(self, plan):
        """Generate all plans (root + dependencies) from a Plan object.
        
        Args:
            plan: Root Plan object
            
        Returns:
            dict: Map of plan_id -> Plan object
        """
        from holos_sdk.types import Plan
        
        processed_plans = set()
        plans_to_process = [plan]
        all_plans = {}
        
        while plans_to_process:
            current_plan = plans_to_process.pop(0)
            if current_plan.id in processed_plans:
                continue
            
            processed_plans.add(current_plan.id)
            all_plans[current_plan.id] = current_plan
            
            for dep_plan in current_plan.depend_plans:
                if isinstance(dep_plan, Plan):
                    plans_to_process.append(dep_plan)
        
        return all_plans

    # TODO(router-developer): call task level agent 的方式需要从 A2A 协议的角度来进一步完善.
    async def _call_agent(
            self, 
            agent_name: str, 
            message: str, 
            tracer: Any, 
            from_objects=None):
        """Call a specialized agent using A2A protocol with tracing support
        
        Args:
            agent_name: Name of the agent to call
            message: Message to send to the agent
            tracer
            from_objects: List of object IDs that this call depends on (optional)
        """
        from holos_sdk.holos_a2a_client_factory import HolosA2AClientFactory
        from a2a.client.client import ClientConfig
        from a2a.client.card_resolver import A2ACardResolver
        
        # NOTE(router-developer): 这里感觉不太对, agent name 有重叠是有可能的问题, 最好还是直接传入 agent url
        # NOTE(router-developer): 平台限制了 agent name 的唯一性, 应该没太大问题
        agent_url = await self.tool_selection_agent.get_agent_url_in_call_agent(
            agent_name
        )

        logger.info(f"Info from routing_agent/agent_executor.py _call_agent(): " + "-" * 30)
        logger.info(f"""Info from routing_agent/agent_executor.py _call_agent():
Calling Agent:{str(agent_name)}\n
Calling URL:{str(agent_url)}\n
Calling Message: {str(message)}\n\n""")
        logger.info(f"Info from routing_agent/agent_executor.py _call_agent(): " + "-" * 30)

        if not agent_url:
            return {
                "success": False,
                "response": f"No Agent URL: Agent {agent_name} has no URL",
            }, ""

        try:
            # Get agent card
            card_resolver = A2ACardResolver(
                httpx_client=self.httpx_client,
                base_url=agent_url
            )
            agent_card = await card_resolver.get_agent_card()
            logger.info(f"Info from routing_agent/agent_executor.py _call_agent(): Retrieved agent card: {agent_card.name} at {agent_card.url}")
            
            client_factory = HolosA2AClientFactory(
                ClientConfig(httpx_client=self.httpx_client),
                tracer=tracer
            )
            
            a2a_client = client_factory.create(agent_card)

            # 构造消息
            message_id = str(uuid.uuid4())
            message_obj = Message(
                role=Role.user,
                parts=[Part(root=TextPart(text=message))],
                message_id=message_id,
            )

            logger.info(f"Info from routing_agent/agent_executor.py _call_agent(): Sending message to {agent_name}")

            async for response in a2a_client.send_message(message_obj, from_objects=from_objects or []):
                if isinstance(response, Message):
                    response_text = ""
                    for part in response.parts:
                        if isinstance(part.root, TextPart):
                            response_text += part.root.text

                    return {
                        "success": True,
                        "response": response_text or f"Agent {agent_name} completed successfully",
                    }, agent_url

                elif isinstance(response, tuple):
                    result_task, result_event = response
                    if isinstance(result_task, Task) and result_task.status.state == TaskState.completed:
                        # Extract response from completed task
                        response_text = ""
                        if result_task.artifacts:
                            for artifact in result_task.artifacts:
                                for part in artifact.parts:
                                    if isinstance(part.root, TextPart):
                                        response_text += part.root.text
                        
                        return {
                            "success": True,
                            "response": response_text or f"Agent {agent_name} completed successfully",
                        }, agent_url

            # If we get here, no valid response was received
            return {
                "success": False,
                "response": f"No valid response received from {agent_name}",
            }, agent_url

        except Exception as e:
            logger.error(f"Error calling agent {agent_name}: {str(e)}", exc_info=True)
            return {
                "success": False,
                "response": f"Error calling {agent_name} agent: {str(e)}",
            }, agent_url

    async def _wait_for_task_completion(
        self,
        a2a_client: A2AClient,
        task: Task,
        agent_name: str,
        max_wait_time: int = 600,
    ) -> Dict[str, Any]:
        """等待任务完成"""
        start_time = time.time()
        current_task = task

        # 定义终止状态和中断状态
        terminal_states = {
            TaskState.completed,
            TaskState.canceled,
            TaskState.failed,
            TaskState.rejected,
        }
        interrupted_states = {TaskState.input_required, TaskState.auth_required}

        # 如果任务已经完成，直接返回
        if current_task.status.state in terminal_states:
            # 追踪已完成的任务
            return self._extract_task_result(current_task, agent_name)

        # 轮询任务状态
        while (
            time.time() - start_time < max_wait_time
            and current_task.status.state not in terminal_states
            and current_task.status.state not in interrupted_states
        ):
            await asyncio.sleep(0.5)

            try:
                # 获取任务状态
                get_task_request = GetTaskRequest(
                    id=str(uuid.uuid4()), params=TaskQueryParams(id=current_task.id)
                )
                response = await a2a_client.get_task(get_task_request)

                if isinstance(response.root, GetTaskSuccessResponse):
                    current_task = response.root.result
                    logger.info(
                        f"Info from routing_agent/agent_executor.py _wait_for_task_completion(): Task {current_task.id} status: {current_task.status.state}"
                    )
                else:
                    logger.info(f"Info from routing_agent/agent_executor.py _wait_for_task_completion(): Error getting task: {response.root.error}")
                    break

            except Exception as e:
                logger.info(f"Info from routing_agent/agent_executor.py _wait_for_task_completion(): Error checking task status: {e}")
                break

        # 处理最终结果
        logger.info(f"Info from routing_agent/agent_executor.py _wait_for_task_completion(): Agent Name {agent_name}")
        logger.info(f"Info from routing_agent/agent_executor.py _wait_for_task_completion(): {str(current_task.status.state)}")
        return self._extract_task_result(current_task, agent_name)

    def _extract_task_result(self, task: Task, agent_name: str) -> Dict[str, Any]:
        """从任务中提取结果"""
        if task.status.state == TaskState.completed:
            response_text = ""
            if task.status.message:
                for part in task.status.message.parts:
                    if isinstance(part.root, TextPart):
                        response_text += part.root.text

            return {
                "success": True,
                "response": response_text
                or f"Agent {agent_name} completed successfully",
            }

        elif task.status.state == TaskState.failed:
            error_message = "Unknown error"
            if task.status.message:
                for part in task.status.message.parts:
                    if isinstance(part.root, TextPart):
                        error_message = part.root.text
                        break

            return {
                "success": False,
                "response": f"Agent {agent_name} failed: {error_message}",
            }

        elif task.status.state == TaskState.canceled:
            return {
                "success": False,
                "response": f"Agent {agent_name} task was canceled",
            }

        elif task.status.state == TaskState.rejected:
            return {
                "success": False,
                "response": f"Agent {agent_name} rejected the task",
            }

        elif task.status.state == TaskState.input_required:
            return {
                "success": False,
                "response": f"Agent {agent_name} requires additional input",
            }

        elif task.status.state == TaskState.auth_required:
            return {
                "success": False,
                "response": f"Agent {agent_name} requires authentication",
            }

        else:
            # 超时或其他状态
            return {
                "success": False,
                "response": f"Timeout or unknown state waiting for agent {agent_name} response",
            }


class RoutingAgentExecutor(AgentExecutor):
    """Routing Agent Executor Implementation."""

    def __init__(self):
        self.agent = RoutingAgent()
        # Initialize LLM client
        self.llm_client = LLMClient()

        logger.info("Info from routing_agent/agent_executor.py __init__(): RoutingAgentExecutor initialized with all components")

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        start_time = time.time()
        logger.info("\n" * 30)
        logger.info(f"Info from routing_agent/agent_executor.py execute(): Beginning the Routing Task at {datetime.now()}")

        _tmp_a2a_task = new_task(context.message)
        _tmp_a2a_task.id = context.task_id
        logger.info(f"Info from routing_agent/agent_executor.py execute(): Created A2A task with ID: {_tmp_a2a_task.id}")
        await event_queue.enqueue_event(_tmp_a2a_task)

        # Get tracer from context (injected by HolosRequestHandler)
        tracer = context.call_context.state["tracer"]
        
        try:

            logger.info("Info from routing_agent/agent_executor.py execute(): Processing routing request with internal event queue handling")
            # logger.info(f"CONTEXT ALL INFO - {', '.join([f'{attr}: {getattr(context, attr, None)}' for attr in dir(context) if not attr.startswith('_') and not callable(getattr(context, attr, None))])}")
            logger.info(f"""Info from routing_agent/agent_executor.py execute():
                        CONTEXT ALL INFO - {', '.join([f'{attr}: {getattr(context, attr, None)}' for attr in dir(context) if not attr.startswith('_') and not callable(getattr(context, attr, None))])}
""")

            await self.agent.process_routing_request_streaming(
                context,
                event_queue,
                tracer,
            )

            logger.info("Info from routing_agent/agent_executor.py execute(): Routing request processing completed successfully")

            logger.info("Info from routing_agent/agent_executor.py execute(): Processing routing request with internal event queue handling")
            logger.info(f"Info from routing_agent/agent_executor.py execute(): Context: {context.context_id}")
            
            logger.info("Info from routing_agent/agent_executor.py execute(): All events have been enqueued successfully")

            execution_time = time.time() - start_time
            logger.info(
                f"Info from routing_agent/agent_executor.py execute(): ✅ Successfully completed routing execution in {execution_time:.2f}s"
            )
            logger.info("Info from routing_agent/agent_executor.py execute(): End the Routing Agent Executor")
            logger.info("\n" * 30)

        except Exception as e:
            execution_time = time.time() - start_time
            logger.error(
                f"""Error from routing_agent/agent_executor.py execute():
                    Error during routing execution after {execution_time:.2f}s: {e}""")

            logger.info(f"""Info from routing_agent/agent_executor.py execute():
                        End the Routing Agent Executor""")
            logger.info("\n" * 30)



    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        logger.info(f"Info from routing_agent/agent_executor.py cancel(): Cancelling context: {context.context_id}")
