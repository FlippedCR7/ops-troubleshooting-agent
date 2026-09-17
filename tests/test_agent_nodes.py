import importlib
import json
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage, ToolMessage


def _load_nodes():
    return importlib.import_module("app.agent.nodes")


def _state_with_tool_calls(tool_calls, executed_tool_keys=None):
    return {
        "messages": [AIMessage(content="", tool_calls=tool_calls)],
        "executed_tool_keys": executed_tool_keys or set(),
    }


def _tool_call(name, args, call_id):
    return {"name": name, "args": args, "id": call_id}


def _message_content(tool_message):
    return json.loads(tool_message.content)


def test_make_tool_key_is_stable_and_distinguishes_arguments():
    nodes = _load_nodes()

    first = nodes.make_tool_key("query", {"service": "order", "limit": 10})
    same = nodes.make_tool_key("query", {"service": "order", "limit": 10})
    reordered = nodes.make_tool_key("query", {"limit": 10, "service": "order"})
    different = nodes.make_tool_key("query", {"service": "order", "limit": 20})

    assert first == same
    assert first == reordered
    assert first != different


def test_importing_nodes_does_not_initialize_llm():
    import app.services.llm_client as llm_client

    nodes = _load_nodes()
    try:
        with patch.object(llm_client, "get_llm") as get_llm_mock:
            importlib.reload(nodes)
            get_llm_mock.assert_not_called()
            assert nodes._llm_with_tools is None
    finally:
        importlib.reload(nodes)


def test_get_llm_with_tools_initializes_lazily_and_reuses_cache():
    nodes = _load_nodes()
    nodes._llm_with_tools = None
    llm = Mock()
    bound_llm = Mock()
    llm.bind_tools.return_value = bound_llm

    with patch.object(nodes, "get_llm", return_value=llm) as get_llm_mock:
        first = nodes.get_llm_with_tools()
        second = nodes.get_llm_with_tools()

    assert first is bound_llm
    assert second is bound_llm
    get_llm_mock.assert_called_once_with()
    llm.bind_tools.assert_called_once_with(nodes.TOOLS, tool_choice="auto")


def test_tools_node_executes_tool_and_records_key():
    nodes = _load_nodes()
    tool = Mock()
    tool.invoke.return_value = {"status": "ok", "cpu": 42}
    args = {"service_name": "order-service"}
    state = _state_with_tool_calls([
        _tool_call("get_cpu_usage", args, "call-1")
    ])

    with patch.object(nodes, "TOOL_MAP", {"get_cpu_usage": tool}):
        result = nodes.tools_node(state)

    tool.invoke.assert_called_once_with(args)
    assert len(result["messages"]) == 1
    assert isinstance(result["messages"][0], ToolMessage)
    assert result["messages"][0].tool_call_id == "call-1"
    assert _message_content(result["messages"][0]) == {"status": "ok", "cpu": 42}
    assert result["executed_tool_keys"] == {
        nodes.make_tool_key("get_cpu_usage", args)
    }


def test_tools_node_skips_duplicate_but_returns_tool_message():
    nodes = _load_nodes()
    tool = Mock()
    args = {"service_name": "order-service"}
    tool_key = nodes.make_tool_key("get_cpu_usage", args)
    state = _state_with_tool_calls(
        [_tool_call("get_cpu_usage", args, "call-duplicate")],
        {tool_key},
    )

    with patch.object(nodes, "TOOL_MAP", {"get_cpu_usage": tool}):
        result = nodes.tools_node(state)

    tool.invoke.assert_not_called()
    assert len(result["messages"]) == 1
    assert isinstance(result["messages"][0], ToolMessage)
    assert result["messages"][0].tool_call_id == "call-duplicate"
    assert _message_content(result["messages"][0])["reason"] == "duplicate tool call"
    assert result["executed_tool_keys"] == {tool_key}


def test_tools_node_enforces_per_round_budget_and_answers_every_call():
    nodes = _load_nodes()
    tools = {name: Mock() for name in ("tool_1", "tool_2", "tool_3")}
    for name, tool in tools.items():
        tool.invoke.return_value = {"status": "ok", "tool": name}
    calls = [
        _tool_call("tool_1", {"value": 1}, "call-1"),
        _tool_call("tool_2", {"value": 2}, "call-2"),
        _tool_call("tool_3", {"value": 3}, "call-3"),
    ]

    with patch.object(nodes, "TOOL_MAP", tools):
        result = nodes.tools_node(_state_with_tool_calls(calls))

    tools["tool_1"].invoke.assert_called_once_with({"value": 1})
    tools["tool_2"].invoke.assert_called_once_with({"value": 2})
    tools["tool_3"].invoke.assert_not_called()
    assert len(result["messages"]) == 3
    assert [message.tool_call_id for message in result["messages"]] == [
        "call-1", "call-2", "call-3"
    ]
    assert all(isinstance(message, ToolMessage) for message in result["messages"])
    assert _message_content(result["messages"][2])["reason"] == (
        "per-round tool budget exceeded"
    )
    assert len(result["executed_tool_keys"]) == nodes.MAX_TOOLS_PER_ROUND == 2


def test_tools_node_returns_error_for_unknown_tool():
    nodes = _load_nodes()
    state = _state_with_tool_calls([
        _tool_call("missing_tool", {"value": 1}, "call-unknown")
    ])

    with patch.object(nodes, "TOOL_MAP", {}):
        result = nodes.tools_node(state)

    assert len(result["messages"]) == 1
    assert isinstance(result["messages"][0], ToolMessage)
    content = _message_content(result["messages"][0])
    assert content["status"] == "error"
    assert "unknown tool" in content["error"]
    assert result["executed_tool_keys"] == set()


def test_tools_node_converts_tool_exception_and_records_key():
    nodes = _load_nodes()
    tool = Mock()
    tool.invoke.side_effect = RuntimeError("database unavailable")
    tool_name = "query_database_status"
    args = {"service_name": "order-service"}
    state = _state_with_tool_calls([
        _tool_call(tool_name, args, "call-failed")
    ])

    with patch.object(nodes, "TOOL_MAP", {tool_name: tool}):
        result = nodes.tools_node(state)

    tool.invoke.assert_called_once_with(args)
    assert len(result["messages"]) == 1
    assert isinstance(result["messages"][0], ToolMessage)
    assert result["messages"][0].tool_call_id == "call-failed"
    content = _message_content(result["messages"][0])
    assert content["status"] == "error"
    assert content["tool"] == tool_name
    assert content["error_type"] == "RuntimeError"
    assert "database unavailable" in content["message"]
    assert nodes.make_tool_key(tool_name, args) in result["executed_tool_keys"]


def test_tools_node_continues_after_one_tool_fails():
    nodes = _load_nodes()
    failed_tool = Mock()
    failed_tool.invoke.side_effect = RuntimeError("database unavailable")
    working_tool = Mock()
    working_tool.invoke.return_value = {"status": "ok", "cpu": 42}
    calls = [
        _tool_call(
            "query_database_status",
            {"service_name": "order-service"},
            "call-failed",
        ),
        _tool_call(
            "get_cpu_usage",
            {"service_name": "order-service"},
            "call-success",
        ),
    ]

    with patch.object(
        nodes,
        "TOOL_MAP",
        {
            "query_database_status": failed_tool,
            "get_cpu_usage": working_tool,
        },
    ):
        result = nodes.tools_node(_state_with_tool_calls(calls))

    failed_tool.invoke.assert_called_once()
    working_tool.invoke.assert_called_once()
    assert len(result["messages"]) == 2
    assert [message.tool_call_id for message in result["messages"]] == [
        "call-failed", "call-success"
    ]
    assert _message_content(result["messages"][0])["status"] == "error"
    assert _message_content(result["messages"][1]) == {"status": "ok", "cpu": 42}
    assert len(result["executed_tool_keys"]) == 2


def test_tools_node_does_not_retry_previously_failed_call():
    nodes = _load_nodes()
    tool = Mock()
    tool_name = "query_database_status"
    args = {"service_name": "order-service"}
    tool_key = nodes.make_tool_key(tool_name, args)
    state = _state_with_tool_calls(
        [_tool_call(tool_name, args, "call-duplicate-failure")],
        {tool_key},
    )

    with patch.object(nodes, "TOOL_MAP", {tool_name: tool}):
        result = nodes.tools_node(state)

    tool.invoke.assert_not_called()
    assert len(result["messages"]) == 1
    assert result["messages"][0].tool_call_id == "call-duplicate-failure"
    assert _message_content(result["messages"][0])["reason"] == (
        "duplicate tool call"
    )
    assert result["executed_tool_keys"] == {tool_key}
