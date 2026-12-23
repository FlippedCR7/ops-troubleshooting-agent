from unittest.mock import Mock, patch

import pytest

from app.agent import nodes
from app.tools.incident_tools import search_incident_cases
from evaluation.offline import call, step


@pytest.mark.parametrize("name", sorted(nodes.RETRYABLE_READS))
def test_timeout_recovers_without_model_replanning(name):
    tool = Mock()
    tool.invoke.side_effect = [TimeoutError(), {"value": 0}]
    request = call(1, name, "sample")
    with patch.object(nodes, "TOOL_MAP", {name:tool}):
        data, keys = step([request], set())
        assert data == [{"value": 0}]
        duplicate, _ = step([request], keys)
        assert duplicate[0]["reason"] == "duplicate tool call"
    assert tool.invoke.call_count == 2


def test_one_retry_per_round_and_no_false_success():
    cpu, mem = Mock(), Mock()
    cpu.invoke.side_effect = mem.invoke.side_effect = TimeoutError()
    calls = [call(1, "get_cpu_usage", "a"), call(2, "get_memory_usage", "a")]
    with patch.object(nodes, "TOOL_MAP", {"get_cpu_usage":cpu, "get_memory_usage":mem}):
        data, keys = step(calls, set())
        assert [d["error_type"] for d in data] == ["TimeoutError"]*2
        skipped, _ = step(calls, keys)
        assert all("已经获得过有效结果" not in r["message"] for r in skipped)
    assert (cpu.invoke.call_count, mem.invoke.call_count) == (2, 1)


@pytest.mark.parametrize("name,exc", [("get_cpu_usage", ValueError()), ("other", TimeoutError())])
def test_no_retry_for_other_errors_or_tools(name, exc):
    tool = Mock()
    tool.invoke.side_effect = exc
    with patch.object(nodes, "TOOL_MAP", {name:tool}):
        data, _ = step([call(1, name, "a")], set())
    assert data[0]["status"] == "error"
    tool.invoke.assert_called_once()


@pytest.mark.parametrize("query,expected", [
    ("request timeout", "INC-005"), ("连接池 timeout", "INC-002"),
    ("服务宕机", "INC-006"), ("CPU占用率高", "INC-004"),
])
def test_topic_wins_over_incidental_match(query, expected):
    assert search_incident_cases(query)["cases"][0]["id"] == expected


def test_room_does_not_imply_memory_failure():
    assert not search_incident_cases("meeting room")["cases"]
