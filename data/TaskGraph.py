import asyncio
from collections import defaultdict, deque
from typing import AsyncGenerator, Dict, Any
from typing import List, Optional

import logging

logger = logging.getLogger(__name__)

# Import Assignment from holos_sdk for official tracing support
from holos_sdk.types import Assignment



class TaskNode:
    def __init__(
        self,
        task_name: str,
        task_description=None,
        dependencies=None,
        agent=None,
        agent_url=None,
    ):
        self.task_name = task_name
        self.task_description = task_description or f"Task {task_name}"
        self.dependencies = dependencies or []
        self.agent = agent
        self.agent_url = agent_url
        self.input_context_message = ""  # 用于存储输入参数
        self.result = None
        self.status = "pending"  # pending, running, success, failed
        self.error = None

    def __repr__(self) -> str:
        # deps = [dep.task_name for dep in self.dependencies]
        # return f"TaskNode({self.task_name}, Description: {self.task_description}, Dependencies: {deps})"
        _tmp_dict = self.__dict__.copy()
        complex_depends = _tmp_dict.pop("dependencies", None)  # 不打印依赖关系
        if complex_depends:
            _tmp_dict["dependencies"] = [dep.task_name for dep in complex_depends]

        return_keys = [
            "task_name",
            "task_description",
            "dependencies",
            "agent",
            "agent_url",
            "input_context_message",
            "result",
            "status",
            "judge_agent_error_attribution",
        ]

        _tmp_dict = {k: v for k, v in _tmp_dict.items() if k in return_keys}

        return str(_tmp_dict)

    def assign_agent(self, agent):
        """分配处理此任务的agent"""
        self.agent = agent

    def clarify_input_output(self):
        """根据agent的输入输出要求配置任务的输入输出"""
        if self.agent is None:
            logger.info(
                f"Info from routing_agent/data/TaskGraph.py clarify_input_output(): [Error]: Node '{self.task_name}' has no agent assigned, skipping input/output assignment"
            )

        # 输入输出是根据 agent的输入输出来决定的
        if self.agent == "Simple Test Agent":
            self.input_requirement = {
                "input_question": "You should replace a question in the form of str here."
            }
            self.output_format = "Simple Test Agent will return a string as the answer."
        # else:
        #     raise NotImplementedError(f"Other agents' input/output assignment not implemented yet: {self.agent}")

    async def run(
            self, 
            routing_agent_a2a_call_task_agent_func, tracer=None, 
            from_objects=None):
        """执行任务
        
        Args:
            routing_agent_a2a_call_task_agent_func: 调用 agent 的函数
            tracer: 仅用于传递给 HolosA2AClientFactory，不直接调用
            from_objects: 依赖对象 ID 列表，用于建立 tracing 依赖链（可选）
        """
        self.status = "running"
        try:
            # 模拟异步任务执行
            logger.info(f"Info from routing_agent/data/TaskGraph.py run(): [EXECUTING] {self.task_name}: {self.task_description}")

            if self.agent:
                logger.info(f"Info from routing_agent/data/TaskGraph.py run(): Using agent: {self.agent}")

            self.result, self.agent_url = await routing_agent_a2a_call_task_agent_func(
                agent_name=self.agent, 
                message=self.input_context_message,
                tracer=tracer,
                from_objects=from_objects
            )

            if self.result["success"]:
                self.status = "success"
                logger.info(f"Info from routing_agent/data/TaskGraph.py run(): [SUCCESS] {self.task_name}")
            else:
                self.status = "failed"
                logger.info(f"Info from routing_agent/data/TaskGraph.py run(): [FAILED] {self.task_name}")
            return self.result

        except Exception as e:
            self.status = "failed"
            self.error = e
            logger.info(f"Info from routing_agent/data/TaskGraph.py run(): [FAILED] {self.task_name}: {e}")
            raise


class TaskDAG:
    def __init__(self, str_task_graph):
        """
        初始化任务DAG

        Args:
            str_task_graph: dict, 新的数据结构
            example: {
                "get_us_president": {
                    "task_description": "Identify the current president of the United States.",
                    "depends_on": [],
                    "agent": "Question Answering Agent",
                    "agent_url": "http://localhost:9000/"
                },
                "get_fr_president": {
                    "task_description": "Identify the current president of France.",
                    "depends_on": [],
                    "agent": "Question Answering Agent",
                    "agent_url": "http://localhost:9000/"
                }
            }
        """
        self.graph_nodes = {}
        self.topo_order = []
        self._build_from_dict(str_task_graph)
        self.DAG_completed = False
        self.DAG_success = False

    def _validate_graph(self, graph: dict):
        """验证图是否有效（无循环依赖）"""
        # 检查所有依赖节点是否都在图中定义
        all_nodes = set(graph.keys())
        for node, node_info in graph.items():
            for dep in node_info.get("depends_on", []):
                if dep not in all_nodes:
                    raise ValueError(f"Node '{node}' depends on undefined node '{dep}'")

    def _topological_sort(self, graph: dict):
        """使用Kahn算法进行拓扑排序"""
        # 计算入度
        indegree = {
            node: len(node_info.get("depends_on", []))
            for node, node_info in graph.items()
        }

        # 找到所有入度为0的节点
        queue = deque([node for node, degree in indegree.items() if degree == 0])
        topo_order = []

        # 构建邻接表（反向：被依赖关系）
        dependents = defaultdict(list)
        for node, node_info in graph.items():
            for dep in node_info.get("depends_on", []):
                dependents[dep].append(node)

        while queue:
            current = queue.popleft()
            topo_order.append(current)

            # 减少依赖当前节点的所有节点的入度
            for dependent in dependents[current]:
                indegree[dependent] -= 1
                if indegree[dependent] == 0:
                    queue.append(dependent)

        # 检查是否存在循环依赖
        if len(topo_order) != len(graph):
            raise ValueError("Graph contains circular dependencies")

        return topo_order

    def _process_agents_inputs_outputs(self):
        # TODO(router-developer): 这里先写 rule-based, 就根据当前的 几个 agents 写 rule-based 的逻辑.

        for node in self.graph_nodes.values():
            if node.agent:
                # 明确 agent 的输入输出
                node.clarify_input_output()
            else:
                logger.info(
                    f"Info from routing_agent/data/TaskGraph.py add_agent_to_node(): Warning: Node '{node.task_name}' has no agent assigned, skipping input/output assignment"
                )

        # TODO(router-developer): Sub Agent-Tool Calling Agent 需要实现一个方法检测当前 Graph 中的节点之间的输入输出是否能够匹配.

    def _build_from_dict(self, task_graph: dict):
        """从新的字典结构构建TaskNode图"""
        self._validate_graph(task_graph)
        self.topo_order = self._topological_sort(task_graph)

        # 按拓扑顺序构建 TaskNode 图
        for node_name in self.topo_order:
            node_info = task_graph[node_name]

            # 获取依赖的 TaskNode 对象
            dep_nodes = []
            for dep_name in node_info.get("depends_on", []):
                if dep_name in self.graph_nodes:
                    dep_nodes.append(self.graph_nodes[dep_name])
                else:
                    raise ValueError(
                        f"Dependency '{dep_name}' not found for node '{node_name}'"
                    )

            # 创建 TaskNode
            self.graph_nodes[node_name] = TaskNode(
                task_name=node_name,
                task_description=node_info.get("task_description", f"Task {node_name}"),
                dependencies=dep_nodes,
                agent=node_info.get("agent"),
                agent_url=node_info.get("agent_url"),
            )

    def __repr__(self):
        """打印图结构"""
        ret_str = ""
        for _key, _val in self.graph_nodes.items():
            ret_str += ","
            ret_str += str(_val)
        ret_str = ret_str[1:]  # 去掉开头的逗号
        ret_str = "[" + ret_str + "]"
        return ret_str
        # return str(self.graph_nodes)

    def add_node(
        self,
        name: str,
        task_description: Optional[str] = None,
        dependencies: Optional[List[str]] = None,
        agent: Optional[str] = None,
        agent_url: Optional[str] = None,
    ):
        """添加新节点"""
        if name in self.graph_nodes:
            raise ValueError(f"Node '{name}' already exists")

        desc = task_description or f"Task {name}"
        dep_nodes = []

        if dependencies:
            for dep_name in dependencies:
                if dep_name not in self.graph_nodes:
                    raise ValueError(f"Dependency '{dep_name}' not found")
                dep_nodes.append(self.graph_nodes[dep_name])

        self.graph_nodes[name] = TaskNode(name, desc, dep_nodes, agent, agent_url)

        # 重新计算拓扑顺序
        task_graph = {
            name: {
                "task_description": node.task_description,
                "depends_on": [dep.task_name for dep in node.dependencies],
                "agent": node.agent,
                "agent_url": node.agent_url,
            }
            for name, node in self.graph_nodes.items()
        }
        self.topo_order = self._topological_sort(task_graph)

    def get_node(self, name: str):
        """获取指定名称的节点"""
        return self.graph_nodes.get(name)

    def __getitem__(self, item):
        """支持使用[]操作符访问节点"""
        return self.graph_nodes[item]

    def __iter__(self):
        """支持迭代"""
        return iter(self.graph_nodes.values())

    def _build_execution_graph(self):
        """构建用于执行的依赖关系图"""
        # 构建入度（依赖计数）与后继表
        indegree = {}
        dependents = defaultdict(list)

        for name, node in self.graph_nodes.items():
            indegree[name] = len(node.dependencies)
            for dep in node.dependencies:
                # 找到依赖节点的名称
                dep_name = None
                for dep_node_name, dep_node in self.graph_nodes.items():
                    if dep_node is dep:
                        dep_name = dep_node_name
                        break

                if dep_name:
                    dependents[dep_name].append(name)

        return indegree, dependents

    async def run_dag_fifo_stream(
        self,
        routing_agent_input_context_func,
        routing_agent_a2a_call_task_agent_func,
        tracer,
        event_queue,
        max_concurrency=3,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        异步流式执行DAG中的所有任务, 并在每个节点完成时产出更新。
        
        Args:
            routing_agent_input_context_func: 构造任务输入上下文的函数
            routing_agent_a2a_call_task_agent_func: 调用子 Agent 的函数
            tracer: 仅用于传递给 HolosA2AClientFactory，不直接调用
            event_queue: EventQueue 实例，用于发送 Assignment 事件
            max_concurrency: 最大并发数
        """
        if not self.graph_nodes:
            logger.info("Info from routing_agent/data/TaskGraph.py execute_streaming(): No tasks to execute")
            return  # 直接结束生成器

        indegree, dependents = self._build_execution_graph()
        queue = deque([name for name, degree in indegree.items() if degree == 0])
        semaphore = asyncio.Semaphore(max_concurrency)

        completed_count = 0
        success_count = 0

        async def worker(node_name: str) -> Dict[str, Any]:

            """工作协程, 执行单个任务并返回其结果。"""
            node = self.graph_nodes[node_name]
            # NOTE(router-developer): 使用 node.task_name (即 plan_id) 作为 object_id，与官方实现对齐
            plan_id = node.task_name

            async with semaphore:
                result_data = {"node_name": node_name}
                try:
                    logger.info(f"Info from routing_agent/data/TaskGraph.py worker(): [START] {node.task_name}")
                    
                    # 创建并发送 Assignment 事件（官方模式：使用 plan_id 作为 object_id）
                    assignment = Assignment(
                        object_id=plan_id,  # 使用 plan_id (node.task_name) 作为被分配的对象ID
                        assignee_id=node.agent_url,  # Agent 的 URL
                        assignee_name=node.agent,  # Agent 的名称
                    )
                    logger.info(f"Info from routing_agent/data/TaskGraph.py worker(): [ASSIGNMENT] Plan '{plan_id}' assigned to agent '{node.agent}' at {node.agent_url}")
                    await event_queue.enqueue_event(assignment)

                    # 使用 plan_id 作为 from_objects，建立正确的依赖链
                    node_task_result = await node.run(
                        routing_agent_a2a_call_task_agent_func,
                        tracer=tracer,
                        from_objects=[plan_id]  # 使用 plan_id 建立依赖链
                    )


                    result_data.update(
                        {"success": True, "result": str(node_task_result)}
                    )
                except Exception as e:
                    logger.error(f"[FAIL] {node.task_name}: {e}", exc_info=True)
                    result_data.update({"success": False, "error": str(e)})

                # 解锁后继节点 (这部分逻辑保持不变)
                for next_node_name in dependents[node_name]:
                    indegree[next_node_name] -= 1
                    if indegree[next_node_name] == 0:
                        queue.append(next_node_name)

                return result_data

        tasks = set()
        total_nodes = len(self.graph_nodes)
        yield {"type": "dag_start", "data": {"total_nodes": total_nodes}}

        while queue or tasks:
            while queue:
                node_name = queue.popleft()
                current_node = self.graph_nodes[node_name]
                await routing_agent_input_context_func(
                    current_node, current_node.dependencies
                )

                # 变化3: 在任务开始前，产出一个 "node_start" 事件
                yield {"type": "node_start", "data": {"node_name": node_name}}

                task = asyncio.create_task(worker(node_name))
                tasks.add(task)

            if not tasks:
                continue

            done, tasks = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)

            # 变化4: 核心逻辑！处理已完成的任务，获取其返回值，并产出 "node_finish" 事件
            for task in done:
                node_result_data = task.result()
                completed_count += 1
                if node_result_data.get("success"):
                    success_count += 1

                yield {
                    "type": "node_finish",
                    "data": node_result_data,
                    "progress": {"completed": completed_count, "total": total_nodes},
                }

        # 变化5: 产出最终的 "dag_finish" 事件
        self.DAG_completed = True

        yield {
            "type": "dag_finish",
            "data": {"total_nodes": total_nodes, "success_nodes": success_count},
        }

    def assign_agents_to_nodes(self, agent_mapping: dict):
        """批量为节点分配agent"""
        for node_name, agent in agent_mapping.items():
            if node_name in self.graph_nodes:
                self.graph_nodes[node_name].assign_agent(agent)
            else:
                logger.info(f"Info from routing_agent/data/TaskGraph.py assign_agents_to_nodes(): Warning: Node '{node_name}' not found")

    def print_graph_structure(self):
        """打印图结构"""
        logger.info("Info from routing_agent/data/TaskGraph.py print_graph_structure(): " + "\n" + "=" * 80)
        logger.info("Info from routing_agent/data/TaskGraph.py print_graph_structure(): GRAPH STRUCTURE:")
        logger.info("Info from routing_agent/data/TaskGraph.py print_graph_structure(): " + "=" * 80)
        for name, node in self.graph_nodes.items():
            deps = [dep.task_name for dep in node.dependencies]
            deps_str = " <- " + ", ".join(deps) if deps else " (root)"
            agent_info = f" | Agent: {node.agent}" if node.agent else ""
            url_info = f" | URL: {node.agent_url}" if node.agent_url else ""
            logger.info(
                f"Info from routing_agent/data/TaskGraph.py print_graph_structure(): {name:15} | {node.task_description[:40]:40}{deps_str}{agent_info}{url_info}"
            )
        logger.info("Info from routing_agent/data/TaskGraph.py print_graph_structure(): " + "=" * 80)


async def main():
    """主函数示例"""
    # 使用新的数据结构
    new_graph_example = {
        "get_us_president": {
            "task_description": "Identify the current president of the United States.",
            "depends_on": [],
            "agent": "Question Answering Agent",
            "agent_url": "http://localhost:9000/",
        },
        "get_fr_president": {
            "task_description": "Identify the current president of France.",
            "depends_on": [],
            "agent": "Question Answering Agent",
            "agent_url": "http://localhost:9000/",
        },
        "plan_trip_nanjing": {
            "task_description": "Plan a trip to Nanjing.",
            "depends_on": [],
            "agent": "Travel Planning Agent",
            "agent_url": "http://localhost:9100/",
        },
        "compare_presidents": {
            "task_description": "Compare the presidents of US and France.",
            "depends_on": ["get_us_president", "get_fr_president"],
            "agent": "Analysis Agent",
            "agent_url": "http://localhost:9200/",
        },
    }

    # 创建任务DAG
    logger.info("Info from routing_agent/data/TaskGraph.py main(): Creating TaskDAG with new structure...")
    task_dag = TaskDAG(new_graph_example)

    # 打印图结构
    task_dag.print_graph_structure()

    # 执行DAG
    # logger.info("\nStarting DAG execution...")
    # await task_dag.run_dag_fifo(max_concurrency=2)


if __name__ == "__main__":
    asyncio.run(main())
