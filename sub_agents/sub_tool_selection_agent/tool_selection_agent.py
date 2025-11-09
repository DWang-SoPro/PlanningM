import json
import requests
from typing import Dict, Optional
from dataclasses import dataclass
import httpx
from llm_client import LLMClient
from tools.search_tool import search_agents_api
from data.TaskGraph import TaskDAG
import logging
from dotenv import load_dotenv
from openai import AzureOpenAI
import os

# 加载 .env 文件
load_dotenv()

logger = logging.getLogger(__name__)


@dataclass
class AgentSearchResult:
    """Agent搜索结果"""
    selected_agent: str  # agent 名称
    selected_agent_url: str  # agent URL (唯一标识)
    available_agents: Dict[str, str]  # agent_name -> agent_description
    available_agent_urls: Dict[str, str]  # agent_name -> agent_url
    reasoning: str = ""
    fallback_used: bool = False


class SubToolSelectionAgent:
    """专门负责搜索和发现其他 Agent 的子代理"""

    def __init__(
        self,
        agent_management_base_url: str,
        predefined_agent_urls: Optional[list] = None,
    ):
        self.llm_client = LLMClient()
        self.agent_management_base_url = agent_management_base_url
        self.httpx_client = httpx.AsyncClient(
            timeout=httpx.Timeout(3000.0, connect=5.0)
        )
        self.simple_llm_client = AzureOpenAI(
            azure_endpoint = os.getenv('azure_endpoint', ''),
            api_key=os.getenv('api_key', ''),
            api_version=os.getenv('api_version', '')
        )
        # 预定义的 agent URLs（如果提供，将仅从这些 URLs 中选择 agents）
        self.predefined_agent_urls = predefined_agent_urls

    async def _fetch_agents_from_urls(self, agent_urls: list) -> tuple[Dict[str, str], Dict[str, str]]:
        """从给定的 agent URLs 通过 full-search API 获取 agent 信息
                
        Args:
            agent_urls: 要搜索的 agent URLs 列表
            
        Returns:
            tuple: (agent_descriptions, agent_url_map)
                - agent_descriptions: Dict[agent_name -> agent_description]
                - agent_url_map: Dict[agent_name -> agent_url]
        """
        all_agents = {}  # agent_name -> agent_description
        agent_url_map = {}  # agent_name -> agent_url

        # 构造 full-search API URL
        api_path = "/api/v1/holos/agents/full-search"
        full_url = f"{'http://10.244.12.78:8000'}{api_path}"
        
        # 准备请求体
        request_body = {"agent_urls": agent_urls}
        
        logger.info(f"Info from routing_agent/sub_agents/sub_tool_selection_agent/tool_selection_agent.py _fetch_agents_from_urls(): Calling full-search API: POST {full_url}")
        logger.info(f"Info from routing_agent/sub_agents/sub_tool_selection_agent/tool_selection_agent.py _fetch_agents_from_urls(): Request body: {json.dumps(request_body, indent=2)}")
        
        try:
            # 发送 POST 请求 (照抄 test_full_search.py)
            response = await self.httpx_client.post(
                full_url,
                json=request_body,
                headers={"Content-Type": "application/json"},
                timeout=30.0
            )
            
            status_code = response.status_code
            logger.info(f"Info from routing_agent/sub_agents/sub_tool_selection_agent/tool_selection_agent.py _fetch_agents_from_urls(): Response Status: {status_code}")
            
            if status_code == 200:
                response_json = response.json()
                logger.info(f"Info from routing_agent/sub_agents/sub_tool_selection_agent/tool_selection_agent.py _fetch_agents_from_urls(): Response Body: {json.dumps(response_json, indent=2, ensure_ascii=False)}")
                
                # 解析响应 (照抄测试结果的格式)
                code = response_json.get("code")
                message = response_json.get("message")
                data = response_json.get("data", {})
                items = data.get("items", [])
                
                logger.info(f"Info from routing_agent/sub_agents/sub_tool_selection_agent/tool_selection_agent.py _fetch_agents_from_urls(): ✓ API returned code={code}, message={message}, total items={len(items)}")
                
                # 遍历 items 提取 agent 信息
                for item in items:
                    agent_name = item.get("name", "")
                    agent_description = item.get("description", "")
                    agent_url = item.get("url", "")
                    
                    if agent_name and agent_url:
                        all_agents[agent_name] = agent_description
                        agent_url_map[agent_name] = agent_url
                        logger.info(f"Info from routing_agent/sub_agents/sub_tool_selection_agent/tool_selection_agent.py _fetch_agents_from_urls():   ✓ Registered: '{agent_name}' -> {agent_url}")
                    else:
                        logger.warning(f"  ✗ Skipping invalid item: name={agent_name}, url={agent_url}")
            else:
                logger.error(f"✗ Full-search API failed: status={status_code}, response={response.text[:200]}")
                
        except Exception as e:
            logger.error(f"✗ Exception calling full-search API: {type(e).__name__}: {e}")
            import traceback
            logger.error(traceback.format_exc())
        
        logger.info(f"Info from routing_agent/sub_agents/sub_tool_selection_agent/tool_selection_agent.py _fetch_agents_from_urls(): Final result: {len(all_agents)} agents fetched successfully")
        logger.info(f"Info from routing_agent/sub_agents/sub_tool_selection_agent/tool_selection_agent.py _fetch_agents_from_urls(): Agent names: {list(all_agents.keys())}")
        logger.info(f"Info from routing_agent/sub_agents/sub_tool_selection_agent/tool_selection_agent.py _fetch_agents_from_urls(): Agent URLs: {list(agent_url_map.values())}")
        
        return all_agents, agent_url_map

    # NOTE(router-developer): 主要的对外接口 1
    async def process_and_assign_agents_for_TaskGraph(
        self, task_graph: TaskDAG
    ) -> TaskDAG:
        """
        Process TaskGraph and assign agents to each node.
        Args:
            task_graph: TaskDAG object with nodes that may or may not have agents assigned
        Returns:
            TaskDAG: Updated task graph with agents assigned to all nodes
        """

        # 按照拓扑顺序处理每个节点
        for node_name in task_graph.topo_order:
            node = task_graph.get_node(node_name)

            if not node:
                logger.info(f"Info from routing_agent/sub_agents/sub_tool_selection_agent/tool_selection_agent.py process_and_assign_agents_for_TaskGraph(): Warning: Node {node_name} not found in graph")
                continue

            logger.info(f"Info from routing_agent/sub_agents/sub_tool_selection_agent/tool_selection_agent.py process_and_assign_agents_for_TaskGraph(): Processing node {node_name}: {node.task_description}")

            # 确定最终使用的 agent
            # NOTE(router-developer): 在秋令营版本中, 所有的 agents 都是由 router agent 来选择的
            # 如果没有指定 agent，使用智能搜索和选择
            search_result = await self._find_agent_for_not_given_agent_task(
                node.task_description
            )

            logger.info(
                f"Info from routing_agent/sub_agents/sub_tool_selection_agent/tool_selection_agent.py process_and_assign_agents_for_TaskGraph(): Node {node_name} will use LLM-searched agent: {search_result.selected_agent}"
            )

            # 更新节点的 agent 信息
            node.agent = search_result.selected_agent
            
            # 直接使用 search_result 中的 agent URL (这才是唯一的 key)
            node.agent_url = search_result.selected_agent_url
            
            logger.info(f"Info from routing_agent/sub_agents/sub_tool_selection_agent/tool_selection_agent.py process_and_assign_agents_for_TaskGraph(): Assigned URL for {node_name}: {node.agent_url}")

        return task_graph

    async def _find_agent_for_not_given_agent_task(
        self, task_description: str
    ) -> AgentSearchResult:
        """简化版agent选择 - 获取所有agents然后直接选择"""

        try:
            # 如果提供了预定义的 agent URLs，从这些 URLs 获取 agents
            assert self.predefined_agent_urls, """Error from _find_agent_for_not_given_agent_task():
            Predefined agent URLs must be provided for _find_agent_for_not_given_agent_task"""
            logger.info(f"Info from routing_agent/sub_agents/sub_tool_selection_agent/tool_selection_agent.py _find_agent_for_not_given_agent_task(): Using predefined agent URLs: {self.predefined_agent_urls}")
            
            # 获取 agents 和对应的 URLs
            all_agents, agent_url_map = await self._fetch_agents_from_urls(self.predefined_agent_urls)

            logger.info(f"""Info from routing_agent/sub_agents/sub_tool_selection_agent/tool_selection_agent.py _find_agent_for_not_given_agent_task():
             Fetched {len(all_agents)} agents for selection
             The agent URL map is: {agent_url_map}
            """)

            # NOTE(router-developer): 这里是过滤清单
            # 过滤掉Planning Agent和Routing Agent
            filtered_agents = {
                k: v
                for k, v in all_agents.items()
                if k not in ["Planning Agent", "Routing Agent", "Tracing Planning Agent"]
            }
            filtered_agent_urls = {
                k: v
                for k, v in agent_url_map.items()
                if k not in ["Planning Agent", "Routing Agent", "Tracing Planning Agent"]
            }

            if not filtered_agents:
                # 如果没有找到任何agents，返回错误
                logger.warning("""Warning from _find_agent_for_not_given_agent_task():
                               No agents available for selection""")
                return AgentSearchResult(
                    selected_agent="General Task Agent",
                    selected_agent_url="",  # 没有可用的 URL
                    available_agents={},
                    available_agent_urls={},
                    reasoning="No agents found",
                    fallback_used=True,
                )

            # 让LLM从所有agents中选择最合适的
            selected_agent = await self._llm_select_from_candidate_agents(
                task_description, filtered_agents
            )
            
            # 获取选中 agent 的 URL
            selected_agent_url = filtered_agent_urls.get(selected_agent, "")

            return AgentSearchResult(
                selected_agent=selected_agent,
                selected_agent_url=selected_agent_url,
                available_agents=filtered_agents,
                available_agent_urls=filtered_agent_urls,
                reasoning=f"Selected from {len(filtered_agents)} available agents",
            )

        except Exception as e:
            logger.info(f"""Error from __find_agent_for_not_given_agent_task()
                        Error in agent selection: {e}
        """)
            # 发生错误时的fallback逻辑
            return AgentSearchResult(
                selected_agent="General Task Agent",
                selected_agent_url="",
                available_agents={},
                available_agent_urls={},
                reasoning=f"Error fallback: {str(e)}",
                fallback_used=True,
            )

    async def _llm_select_from_candidate_agents(
        self, task_description: str, all_agents: Dict[str, str]
    ) -> str:
        
        """
        让LLM用 ReAct 风格推理，从所有agents中选择最合适的，并以JSON格式输出选择原因和代理名称
        """
        selection_prompt = f"""
你需要用推理（ReAct）方式，从以下所有可用的代理中选择最适合完成指定任务的一个代理。

用户任务: "{task_description}"

可用代理列表:
{str(json.dumps(all_agents, indent=4, ensure_ascii=False))}

请你分步思考，先分析任务需求，再分析每个代理的能力，最后做出选择。请严格按照如下格式输出（JSON）：

{{
  "reason": "<你的分析过程>",
  "selected_agent": "<你最终选择的代理名称>"
}}

注意事项：
- 如果没有明显适合的专业代理，可以选择通用型代理。
- 只输出上述格式的合法JSON，不要添加任何额外文本。
"""

        max_retries = 5
        for attempt in range(max_retries):
            try:
                # 使用 JSON 模式直接调用 OpenAI SDK
                system_prompt = "You are an intelligent agent that can understand and process user requests."
                response = self.simple_llm_client.chat.completions.create(
                    model="gpt-4o",
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": selection_prompt}
                    ],
                    response_format={"type": "json_object"}
                )
                llm_response = response.choices[0].message.content or ""
                
                logger.info(
                    f"Info from routing_agent/sub_agents/sub_tool_selection_agent/tool_selection_agent.py _llm_select_from_candidate_agents(): \nLLM selection prompt (ReAct-JSON) attempt {attempt + 1}: \n{selection_prompt}\n"
                )
                logger.info(
                    f"Info from routing_agent/sub_agents/sub_tool_selection_agent/tool_selection_agent.py _llm_select_from_candidate_agents(): \nLLM selected agent (ReAct-JSON) attempt {attempt + 1}: \n{llm_response}\n"
                )
                
                # 直接解析 JSON，不需要手动 parse
                data = json.loads(llm_response)
                selected_agent = data.get("selected_agent", "").strip()

                # 检查选择的代理是否在可用代理列表中
                if selected_agent in all_agents:
                    logger.info(
                        f"Info from routing_agent/sub_agents/sub_tool_selection_agent/tool_selection_agent.py _llm_select_from_candidate_agents(): Successfully selected valid agent '{selected_agent}' on attempt {attempt + 1}"
                    )
                    return selected_agent
                else:
                    logger.info(
                        f"Info from routing_agent/sub_agents/sub_tool_selection_agent/tool_selection_agent.py _llm_select_from_candidate_agents(): Attempt {attempt + 1}: Selected agent '{selected_agent}' not in available agents"
                    )

            except Exception as e:
                # logger.info(
                #     f"Error in LLM agent selection (ReAct-JSON) attempt {attempt + 1}: {e}"
                # )
                logger.info(f"""Error in routing_agent/sub_agents/sub_tool_selection_agent/tool_selection_agent.py __llm_select_from_candidate_agents()
                            Error in LLM agent selection (ReAct-JSON) attempt {attempt + 1}: {e}
            """)

        # 所有尝试都失败了，使用fallback
        logger.info(f"Info from routing_agent/sub_agents/sub_tool_selection_agent/tool_selection_agent.py _llm_select_from_candidate_agents(): All {max_retries} attempts failed, using fallback selection")
        return self._get_best_agent_from_accumulated(all_agents, task_description)

    async def _get_agent_url(
        self, agent_name: str, available_agents: Dict[str, str]
    ) -> Optional[str]:
        """获取代理的 URL（需要从 agent management API 获取）"""
        try:
            # 从 agent management API 获取 URL
            search_url = (
                f"{self.agent_management_base_url}?limit=20&search={agent_name}"
            )
            response = requests.get(search_url, timeout=30)

            if response.status_code == 200:
                data = response.json()["data"]
                items = data.get("items", [])

                for agent in items:
                    if agent.get("name") == agent_name:
                        return agent.get("url")

                # 如果没有找到精确匹配，返回第一个
                if items:
                    return items[0].get("url")

            return None

        except Exception as e:
            logger.info(f"Info from routing_agent/sub_agents/sub_tool_selection_agent/tool_selection_agent.py _get_agent_url(): Error getting agent URL for {agent_name}: {e}")
            return None

    def _get_best_agent_from_accumulated(
        self, accumulated_agents: Dict[str, str], task_description: str
    ) -> str:
        """从累积的agents中选择最佳的agent"""
        if not accumulated_agents:
            return "Simple Test Agent"

        # 优先选择通用agents
        preferred_agents = [
            "Simple Test Agent",
            "general_agent",
            "general",
            "assistant",
        ]

        for preferred in preferred_agents:
            if preferred in accumulated_agents:
                return preferred

        # 如果没有优选的，返回第一个
        return list(accumulated_agents.keys())[0]

    async def _find_agent_for_given_agent_task(
        self, agent_name: str, task_description: str = ""
    ) -> AgentSearchResult:
        """为指定 Agent 的任务找到 task-level Agent"""
        try:
            # 如果提供了预定义的 agent URLs，从这些 URLs 获取 agents
            assert self.predefined_agent_urls, 'Predefined agent URLs must be provided for given-agent search'
            logger.info(f"Info from routing_agent/sub_agents/sub_tool_selection_agent/tool_selection_agent.py _find_agent_for_given_agent_task(): Using predefined agent URLs to find: {agent_name}")
            
            # 获取 agents 和对应的 URLs
            available_agents, available_agent_urls = await self._fetch_agents_from_urls(self.predefined_agent_urls)

            # NOTE(router-developer): 这里是过滤清单
            # 过滤掉 Planning Agent 和 Routing Agent
            filtered_agents = {
                k: v
                for k, v in available_agents.items()
                if k not in ["Planning Agent", "Routing Agent"]
            }
            filtered_agent_urls = {
                k: v
                for k, v in available_agent_urls.items()
                if k not in ["Planning Agent", "Routing Agent"]
            }

            if agent_name in filtered_agents:
                selected_agent = agent_name
                selected_agent_url = filtered_agent_urls.get(agent_name, "")
                reasoning = f"Found specified agent: {agent_name}"
            else:
                logger.info(f"Info from routing_agent/sub_agents/sub_tool_selection_agent/tool_selection_agent.py _find_agent_for_given_agent_task(): Warning: Specified agent '{agent_name}' not found")
                # 如果指定的代理不存在，使用智能搜索
                return await self._find_agent_for_not_given_agent_task(task_description)

            return AgentSearchResult(
                selected_agent=selected_agent,
                selected_agent_url=selected_agent_url,
                available_agents=filtered_agents,
                available_agent_urls=filtered_agent_urls,
                reasoning=reasoning,
            )

        except Exception as e:
            logger.info(f"""
                        Error in routing_agent/sub_agents/sub_tool_selection_agent/tool_selection_agent.py __find_agent_for_given_agent_task()
                        Error searching specific agent {agent_name}: {e}
        """)
            return await self._find_agent_for_not_given_agent_task(task_description)

    # NOTE(router-developer): 主要的对外接口 2
    async def get_agent_url_in_call_agent(self, agent_name: str) -> Optional[str]:
        """获取代理的 URL（需要从 agent management API 获取）"""
        search_result = await self._find_agent_for_given_agent_task(agent_name)
        available_agents = search_result.available_agents

        # 获取 agent URL - 这里需要从 available_agents 获取 URL
        agent_url = await self._get_agent_url(agent_name, available_agents)
        return agent_url