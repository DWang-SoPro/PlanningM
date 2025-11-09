from typing import Dict, List, Optional, Any
from dataclasses import dataclass
import httpx
from llm_client import LLMClient
from data.TaskGraph import TaskNode
import logging

logger = logging.getLogger(__name__)


class SubToolCallingAgent:
    """专门负责搜索和发现其他 Agent 的子代理"""

    def __init__(self):
        self.llm_client = LLMClient()
        self.httpx_client = httpx.AsyncClient(
            timeout=httpx.Timeout(3000.0, connect=5.0)
        )

    # NOTE(router-developer): ToolCallingAgent 可以有一个整体的 Context Management管理方法.
    def add_context_info(
        self, task_dag: Optional[str] = None, task_description: Optional[str] = None
    ):
        self.task_dag = task_dag
        self.task_description = task_description

    async def SubToolCallingAgent_InputContextConstructor(
        self, current_task_node: TaskNode, previous_task_nodes: List[TaskNode]
    ):
        # TODO 1(router-developer): 实现 Sub Agent-Tool Calling Agent 用于构建输入上下文的逻辑. Context Engineering.
        # TODO 2(router-developer): input_context 暂时使用 str 类型, 后续升级成 A2A 协议.

        for previous_node in previous_task_nodes:
            if previous_node.result is None:
                # FIXME(router-developer): 这里后续应该如何进行处理?
                logger.info(
                    f"Info from routing_agent/sub_agents/sub_tool_calling_agent/tool_calling_agent.py SubToolCallingAgent_InputContextConstructor(): [Error]: Previous task node '{previous_node.task_name}' has no result, skipping it in context construction for current task node '{current_task_node.task_name}'."
                )

        current_task_node.input_context_message = f"""
请你解决下面这个问题: {str(current_task_node.task_description)}.
"""
        for previous_node in previous_task_nodes:
            # NOTE: 将前序任务节点的结果添加到当前任务节点的输入参数中
            current_task_node.input_context_message += f"""\n
前序任务节点 {str(previous_node.task_name)} 的结果是: {str(previous_node.result)}
"""

    # NOTE(router-developer): 这种 context management 中将整个 DAG 的结构也告诉 Agent
    async def SubToolCallingAgent_InputContextConstructor_FullDAGInfo(
        self, current_task_node: TaskNode, previous_task_nodes: List[TaskNode]
    ):
        # TODO 1(router-developer): 实现 Sub Agent-Tool Calling Agent 用于构建输入上下文的逻辑. Context Engineering.
        # TODO 2(router-developer): input_context 暂时使用 str 类型, 后续升级成 A2A 协议.

        for previous_node in previous_task_nodes:
            if previous_node.result is None:
                # FIXME(router-developer): 这里后续应该如何进行处理?
                logger.info(
                    f"Info from routing_agent/sub_agents/sub_tool_calling_agent/tool_calling_agent.py SubToolCallingAgent_InputContextConstructor_FullDAGInfo(): [Error]: Previous task node '{previous_node.task_name}' has no result, skipping it in context construction for current task node '{current_task_node.task_name}'."
                )

        current_task_node.input_context_message = f"""
你是一个大型任务的子代理, 你正在和这个大型任务的其他子代理进行协作共同解决一个大任务, 你只需要关注你前序任务节点的执行结果, 然后根据这些结果来解决当前任务节点的问题.
你们当前共同需要解决的大任务的 DAG 结构是: {str(self.task_dag)}.
你是这个 DAG 中的一个子任务节点, 你的任务名称是: {str(current_task_node.task_name)}.
你当前需要解决的问题是: {str(current_task_node.task_description)}.
"""
        for previous_node in previous_task_nodes:
            # NOTE: 将前序任务节点的结果添加到当前任务节点的输入参数中
            current_task_node.input_context_message += f"""\n
你的前序任务节点 {str(previous_node.task_name)} 的结果是: {str(previous_node.result)}
"""

    async def _call_llm(self, prompt: str) -> str:
        """调用LLM"""
        try:
            system_prompt = "You are an intelligent agent that can understand and process user requests."
            response = await self.llm_client.simple_chat(
                prompt, system_prompt=system_prompt
            )
            return response
        except Exception as e:
            logger.info(f"Info from routing_agent/sub_agents/sub_tool_calling_agent/tool_calling_agent.py _call_llm(): Error calling LLM: {e}")
            raise e
