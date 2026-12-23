from unittest.mock import Mock, patch

import pytest
from langchain_core.messages import AIMessage
from app.agent import nodes
from evaluation.stall import simulate


@pytest.mark.parametrize("kind,rounds,attempts", [
    ("duplicate", 3, 1), ("unknown", 2, 0), ("timeout", 2, 4),
])
def test_stall_returns_message_not_graph_error(kind, rounds, attempts):
    output = simulate(kind)
    assert output["rounds"] == rounds
    assert output["attempts"] == attempts
    assert "停止自动排查" in output["status"]


def test_tool_round_cap_stops_even_with_successful_calls():
    with patch.object(nodes,"get_llm_with_tools") as model:
        reply = nodes.agent_node({"tool_rounds":6})["messages"][0]
    model.assert_not_called()
    assert not reply.tool_calls
    assert "轮数上限" in reply.content


@pytest.mark.parametrize("result,expected", [
    ({"cpu_usage":0}, 0), ({"status":"running"},0),
    ({"error":"service not found"},2), ({"status":"error"},2),
    ({"cases":[]},2),
])
def test_only_evidence_resets_stall_counter(result, expected):
    name = "search_incident_cases" if "cases" in result else "get_cpu_usage"
    calls = [{"name":name,"args":{},"id":"a"}]
    state = {"messages":[AIMessage(content="",tool_calls=calls)],
             "executed_tool_keys":set(), "stalled_rounds":1, "tool_rounds":2}
    tool = Mock()
    tool.invoke.return_value = result
    with patch.dict(nodes.TOOL_MAP, {name:tool}):
        update = nodes.tools_node(state)
    assert update["stalled_rounds"] == expected
    assert update["tool_rounds"] == 3
    assert update["messages"][0].tool_call_id == "a"
