from langchain_core.messages import AIMessage

from app.agent.graph import route_after_agent


def test_route_after_agent_returns_tools_when_tool_calls_exist():
    state = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_cpu_usage",
                        "args": {"service_name": "order-service"},
                        "id": "call-1",
                    }
                ],
            )
        ],
        "executed_tool_keys": set(),
    }

    assert route_after_agent(state) == "tools"


def test_route_after_agent_returns_end_without_tool_calls():
    state = {
        "messages": [AIMessage(content="诊断完成")],
        "executed_tool_keys": set(),
    }

    assert route_after_agent(state) == "end"
