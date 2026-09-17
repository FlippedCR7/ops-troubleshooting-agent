from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.agent.prompts import SYSTEM_PROMPT
from app.agent.runner import run_agent


def test_run_agent_builds_initial_state_and_returns_graph_result():
    user_query = "user-service 最近经常 timeout，帮我排查一下。"
    graph_result = {
        "messages": [AIMessage(content="测试诊断结果")],
        "executed_tool_keys": {"test-tool-key"},
    }

    with patch("app.agent.runner.graph.invoke", return_value=graph_result) as invoke:
        result = run_agent(user_query)

    assert result is graph_result
    invoke.assert_called_once()
    initial_state = invoke.call_args.args[0]
    assert len(initial_state["messages"]) == 2
    assert isinstance(initial_state["messages"][0], SystemMessage)
    assert initial_state["messages"][0].content == SYSTEM_PROMPT
    assert isinstance(initial_state["messages"][1], HumanMessage)
    assert initial_state["messages"][1].content == user_query
    assert initial_state["executed_tool_keys"] == set()
    assert invoke.call_args.kwargs["config"] == {"recursion_limit": 20}
