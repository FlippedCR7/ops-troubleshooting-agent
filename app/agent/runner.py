"""LangGraph Agent 运行入口。"""

from langchain_core.messages import HumanMessage, SystemMessage

from app.agent.graph import graph
from app.agent.prompts import SYSTEM_PROMPT
from app.agent.state import AgentState


def run_agent(user_query: str) -> AgentState:
    """使用指定用户问题运行 Agent，并返回最终状态。"""
    initial_state = {
        "messages": [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_query),
        ],
        "executed_tool_keys": set(),
    }

    return graph.invoke(
        initial_state,
        config={"recursion_limit": 20},
    )


if __name__ == "__main__":
    result = run_agent("order-service 最近响应很慢，帮我排查一下。")

    print("\n========== Graph 最终结果 ==========")
    print("\n最终回复：")
    print(result["messages"][-1].content)

    print("\n已经执行的工具：")
    for tool_key in result["executed_tool_keys"]:
        print(tool_key)
