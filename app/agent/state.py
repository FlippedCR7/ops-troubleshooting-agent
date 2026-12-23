"""
LangGraph Agent 状态定义。

State 用于在不同节点之间传递：
- 对话消息
- 已经执行过的工具
"""

from typing import Annotated

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from typing_extensions import NotRequired, TypedDict


class AgentState(TypedDict):
    """
    智能运维 Agent 的共享状态。
    """

    messages: Annotated[list[AnyMessage], add_messages]

    executed_tool_keys: set[str]
    stalled_rounds: NotRequired[int]
    tool_rounds: NotRequired[int]
