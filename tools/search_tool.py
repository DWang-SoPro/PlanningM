from typing import Dict, List, Optional, Any
import requests
import logging

logger = logging.getLogger(__name__)


def build_search_url(base_url, search_params: Dict[str, Any]) -> str:
    """构造搜索 URL"""

    # 添加 limit 参数
    limit = search_params.get("limit", 10)
    url = f"{base_url}?limit={limit}"

    # 添加 search 参数
    search_keywords = search_params.get("search_keywords", [])
    if search_keywords:
        # 将关键词用 & 连接
        search_query = "&".join(search_keywords)
        url += f"&search={search_query}"

    return url


async def search_agents_api(base_search_url, search_params: Dict[str, Any]):
    search_log = ""

    """调用搜索 API 获取相关 Agent"""

    # 构造搜索 URL
    search_url = build_search_url(base_search_url, search_params)

    logger.info(f"Searching agents with URL: {search_url}")

    # 发送搜索请求
    response = requests.get(search_url, timeout=30)

    if response.status_code == 200:
        data = response.json()["data"]
        search_log += f"\n\n\nSearch API response: {data}\n\n\n"
        items = data.get("items", [])

        logger.info(f"Found {len(items)} agents from search")
        # 构造 agent_name -> agent_description 的映射
        agent_dict = {}
        for agent in items:
            agent_name = agent.get("name", "")
            agent_description = agent.get("description", "No description available")
            agent_skills = agent.get("skills", [])
            if agent_name:
                agent_dict[agent_name] = {
                    "agent_description": agent_description,
                    "agent_skills": agent_skills,
                }

        return agent_dict, search_log

    raise Exception(
        f"Search API request failed with status code {response.status_code}: {response.text}"
    )
