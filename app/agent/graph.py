"""
LangGraph 智能运维故障排查 Agent。

流程：START -> agent -> tools -> agent -> ... -> END
"""

from langgraph.graph import END, START, StateGraph

from app.agent.nodes import agent_node, tools_node
from app.agent.state import AgentState


def route_after_agent(state: AgentState) -> str:
    """根据 Agent 最新回复决定进入 tools 或 END。"""
    last_message = state["messages"][-1]

    if last_message.tool_calls:
        print("\n路由决定：agent -> tools")
        return "tools"

    print("\n路由决定：agent -> END")
    return "end"


builder = StateGraph(AgentState)

builder.add_node("agent", agent_node)
builder.add_node("tools", tools_node)

builder.add_edge(START, "agent")
builder.add_conditional_edges(
    "agent",
    route_after_agent,
    {
        "tools": "tools",
        "end": END,
    },
)
builder.add_edge("tools", "agent")

graph = builder.compile()
