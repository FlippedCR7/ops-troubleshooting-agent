"""
DeepSeek LLM 客户端。

负责创建项目统一使用的 LLM 实例。
"""

import os

from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek


load_dotenv()


def get_llm(*, max_retries: int = 1) -> ChatDeepSeek:
    """
    创建 DeepSeek Chat Model。

    当前开发阶段关闭 thinking mode，
    先专注于学习 Tool Calling 和 Agent 主流程。
    """
    api_key = os.getenv("DEEPSEEK_API_KEY")
    model_name = os.getenv("MODEL_NAME", "deepseek-v4-flash")
    max_tokens = int(os.getenv("MAX_LLM_TOKENS", "300"))

    if not api_key:
        raise ValueError("DEEPSEEK_API_KEY is not configured")

    return ChatDeepSeek(
        model=model_name,
        api_key=api_key,
        max_tokens=max_tokens,
        temperature=0,
        max_retries=max_retries,
        extra_body={
            "thinking": {
                "type": "disabled"
            }
        },
    )