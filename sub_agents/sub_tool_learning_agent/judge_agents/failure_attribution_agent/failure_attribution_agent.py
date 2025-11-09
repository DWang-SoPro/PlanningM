import os
from openai import AzureOpenAI
from dotenv import load_dotenv
from typing import Optional, Dict
import json

import sys
import logging
from sub_agents.system_prompts import (
    FAILURE_ATTRIBUTION_AGENT_JUDGE_SYSTEM_PROMPT, 
    FAILURE_ATTRIBUTION_AGENT_FAILURE_ATTRIBUTION_SYSTEM_PROMPT,
)


logger = logging.getLogger(__name__)

logger.info(
    f"The sys.path in simple_call.py is: {sys.path}"
)  # 输出当前的Python路径，检查是否包含了正确的模块路径
logger.info(sys.path)  # 输出当前的Python路径，检查是否包含了正确的模块路径


class FailureAttributionAgent:
    def __init__(self):
        """初始化故障归因代理"""
        load_dotenv(dotenv_path=".env")
        logger.info(
            f"Simple call.py " + os.getenv("azure_endpoint", "")
        )  # 输出环境变量，检查是否正确加载
        self.client = AzureOpenAI(
            azure_endpoint=os.getenv("azure_endpoint", ""),
            api_key=os.getenv("api_key", ""),
            api_version=os.getenv("api_version", "2025-04-01-preview"),
        )



    def judge_conversation(
        self, problem: str, chat_content: str, model: str = "gpt-4o"
    ) -> Dict[str, str]:
        """
        判断对话是否成功解决了问题

        Args:
            problem: 要解决的问题描述
            chat_content: 多代理对话内容
            model: 使用的模型名称

        Returns:
            包含判断结果和原因的字典
        """
        # 使用从 system_prompts 导入的提示词
        prompt = FAILURE_ATTRIBUTION_AGENT_JUDGE_SYSTEM_PROMPT.format(
            problem=problem,
            chat_content=chat_content
        )

        messages = [
            {
                "role": "system",
                "content": "You are an objective judge evaluating conversation quality.",
            },
            {"role": "user", "content": prompt},
        ]

        max_retries = 3
        last_result = "No response"
        
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=model, 
                    messages=messages,  # type: ignore
                    response_format={"type": "json_object"}
                )
                result = response.choices[0].message.content
                
                if result is None:
                    raise ValueError("Response content is None")
                    
                last_result = result
                
                # 直接解析 JSON
                data = json.loads(result)
                judgment = str(data.get("judgment", "UNKNOWN")).strip()
                reason = str(data.get("reason", "Could not parse response")).strip()
                
                logger.info(f"Judge conversation attempt {attempt + 1}: {result}")
                
                return {"judgment": judgment, "reason": reason, "full_response": result}
                
            except Exception as e:
                logger.info(f"Error in judge conversation attempt {attempt + 1}: {e}")
                
        # 所有尝试都失败，返回默认值
        return {
            "judgment": "UNKNOWN", 
            "reason": f"JSON parsing failed after {max_retries} attempts", 
            "full_response": last_result
        }

    def analyze_failure_attribution(
        self,
        problem: str,
        chat_content: str,
        judge_reason: str,
        ground_truth: Optional[str] = None,
        model: str = "gpt-4o",
    ) -> Dict[str, str]:
        """
        执行故障归因分析

        Args:
            problem: 要解决的问题描述
            chat_content: 多代理对话内容
            judge_reason: 判断为失败的原因
            ground_truth: 问题的正确答案（可选）
            model: 使用的模型名称

        Returns:
            AI分析结果
        """


        def build_attribution_prompt(
            problem: str,
            chat_content: str,
            judge_reason: str,
            ground_truth: Optional[str] = None,
        ) -> str:
            """
            构建故障归因分析的提示词

            Args:
                problem: 要解决的问题描述
                chat_content: 多代理对话内容
                judge_reason: 判断为失败的原因
                ground_truth: 问题的正确答案（可选）

            Returns:
                构建好的提示词字符串
            """
            ground_truth_section = ""
            if ground_truth:
                ground_truth_section = (
                    f"The correct answer for the problem is: {ground_truth}\n"
                )

            prompt = FAILURE_ATTRIBUTION_AGENT_FAILURE_ATTRIBUTION_SYSTEM_PROMPT.format(
                problem=problem,
                ground_truth_section=ground_truth_section,
                judge_reason=judge_reason,
                chat_content=chat_content,
            )

            return prompt
        

        prompt = build_attribution_prompt(
            problem, chat_content, judge_reason, ground_truth
        )

        messages = [
            {
                "role": "system",
                "content": "You are a helpful assistant skilled in analyzing conversation failures.",
            },
            {"role": "user", "content": prompt},
        ]

        max_retries = 3
        last_result = "No response"
        last_error = "Unknown error"
        
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=model, 
                    messages=messages,  # type: ignore
                    response_format={"type": "json_object"}
                )
                result = response.choices[0].message.content
                
                if result is None:
                    raise ValueError("Response content is None")
                
                last_result = result
                
                # 直接解析 JSON
                data = json.loads(result)
                
                logger.info(f"Attribution analysis attempt {attempt + 1}: {result}")
                
                return {
                    "error_agent_name": str(data.get("error_agent_name", "")),
                    "error_task": str(data.get("error_task", "")),
                    "error_attribution_reason": str(data.get("error_attribution_reason", "")),
                    "full_response": result,
                }
                
            except Exception as e:
                logger.info(f"Error in attribution analysis attempt {attempt + 1}: {e}")
                last_error = str(e)
                
        # 所有尝试都失败，返回默认值
        return {
            "error_agent_name": "",
            "error_task": "",
            "error_attribution_reason": f"JSON parsing failed after {max_retries} attempts: {last_error}",
            "full_response": last_result,
            "parse_error": last_error,
        }

    def full_analysis(
        self,
        problem: str,
        multi_agent_interaction_history: str,
        all_task_names: Optional[list[str]] = None,
        ground_truth: Optional[str] = None,
        model: str = "gpt-4o",
    ) -> Dict[str, str]:
        """
        执行完整的分析流程：先判断，如果失败则进行错误归因, 额外功能, 保证错误归因的 task 一定在 all_task_names 里面.

        Args:
            problem: 要解决的问题描述
            chat_content: 多代理对话内容
            ground_truth: 问题的正确答案（可选）
            model: 使用的模型名称

        Returns:
            包含判断结果和归因分析的字典
        """
        # 第一步：判断对话是否成功
        judge_result = self.judge_conversation(
            problem, multi_agent_interaction_history, model
        )

        result = {
            "judgment": judge_result["judgment"],
            "judge_reason": judge_result["reason"],
            "judge_full_response": judge_result["full_response"],
        }

        # 第二步：如果判断为失败，则进行错误归因
        if judge_result["judgment"] == "FAIL":
            for _attempt in range(5):
                attribution_result = self.analyze_failure_attribution(
                    problem,
                    multi_agent_interaction_history,
                    judge_result["reason"],
                    ground_truth,
                    model,
                )
                if (
                    all_task_names is not None
                    and attribution_result["error_task"] not in all_task_names
                ):
                    logger.info(
                        f"[Error]: Attribution task name {attribution_result['error_task']} not in all_task_names, retrying {_attempt + 1}/5"
                    )
                    continue
                else:
                    result = {**result, **attribution_result}
                    break

        return result

