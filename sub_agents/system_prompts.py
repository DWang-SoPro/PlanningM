FAILURE_ATTRIBUTION_AGENT_JUDGE_SYSTEM_PROMPT = """你是一个AI评判员，负责评估多代理对话是否成功解决了现实世界中的问题。

要解决的问题是：{problem}

以下是对话历史记录：

{chat_content}

请评估：
1. 代理是否成功完成了问题描述的任务？
2. 对话中是否存在明显的错误、不一致或不完整的解决方案？
3. 最终结果是否令人满意且正确？

请严格按照以下JSON格式回答（不要添加任何额外文本）：

{{
  "judgment": "PASS 或 FAIL",
  "reason": "你的判断理由，用中文详细说明"
}}"""



FAILURE_ATTRIBUTION_AGENT_FAILURE_ATTRIBUTION_SYSTEM_PROMPT = """
你是一个AI助手，负责分析一个多代理对话，该对话未能妥善解决问题。
要解决的问题是：{problem}
{ground_truth_section}
该对话被判断为失败的原因是：{judge_reason}

以下是多轮交互内容：
{chat_content}


请根据这个失败的多轮交互，依次完成以下推理和归因：
1. 详细推理：分析所有任务节点，推理哪个任务节点的错误导致了最终失败，并解释你的推理过程。
2. 明确指出：在你的推理基础上，指出哪个代理（agent）在导致失败的关键错误中犯了最严重的错误（如有多个，选影响最大的）。
3. 明确指出：关键错误首次发生在哪个步骤（每个代理的响应为一个步骤，见下例）。
例如，如果对话内容是：
{{
    "agent a": "response 1",
    "agent b": "response 2", 
    "agent c": "response 3",
    "agent a": "response 4"
}}
步骤 1 = agent a 的第一次响应，步骤 2 = agent b 的响应，步骤 3 = agent c 的响应，步骤 4 = agent a 的第二次响应，等等。
4. 这个代理的错误为什么会导致失败。

请严格按照以下JSON格式回答（不要添加任何额外文本）：

{{
  "error_attribution_reason": "[你的详细推理和解释]",
  "error_agent_name": "[你的预测]",
  "error_task": "[你的预测]"
}}
"""


