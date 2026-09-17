from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.main import app


client = TestClient(app)


def test_health_returns_ok():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_diagnose_returns_answer_and_ordered_tool_calls():
    query = "order-service 最近响应很慢，帮我排查一下"
    agent_result = {
        "messages": [
            HumanMessage(content=query),
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "get_service_status", "args": {}, "id": "call-1"},
                    {"name": "get_cpu_usage", "args": {}, "id": "call-2"},
                ],
            ),
            ToolMessage(content="{}", tool_call_id="call-1"),
            ToolMessage(content="{}", tool_call_id="call-2"),
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "get_memory_usage", "args": {}, "id": "call-3"},
                ],
            ),
            ToolMessage(content="{}", tool_call_id="call-3"),
            AIMessage(content="最终诊断结果"),
        ],
        "executed_tool_keys": {"unordered-key"},
    }

    with patch("app.api.routes.run_agent", return_value=agent_result) as run_agent:
        response = client.post("/api/v1/diagnose", json={"query": query})

    assert response.status_code == 200
    assert response.json() == {
        "status": "success",
        "query": query,
        "answer": "最终诊断结果",
        "tool_calls": [
            "get_service_status",
            "get_cpu_usage",
            "get_memory_usage",
        ],
    }
    run_agent.assert_called_once_with(query)


@pytest.mark.parametrize("query", ["", "   "])
def test_diagnose_rejects_empty_query_without_running_agent(query):
    with patch("app.api.routes.run_agent") as run_agent:
        response = client.post("/api/v1/diagnose", json={"query": query})

    assert response.status_code == 422
    run_agent.assert_not_called()


def test_diagnose_strips_query_before_running_agent():
    agent_result = {
        "messages": [AIMessage(content="未发现明显异常")],
        "executed_tool_keys": set(),
    }

    with patch("app.api.routes.run_agent", return_value=agent_result) as run_agent:
        response = client.post(
            "/api/v1/diagnose",
            json={"query": "   order-service 最近很慢   "},
        )

    assert response.status_code == 200
    assert response.json()["query"] == "order-service 最近很慢"
    run_agent.assert_called_once_with("order-service 最近很慢")


def test_diagnose_returns_500_when_agent_raises():
    with (
        patch(
            "app.api.routes.run_agent",
            side_effect=RuntimeError("sensitive internal failure"),
        ),
        patch("app.api.routes.logger") as logger,
    ):
        response = client.post(
            "/api/v1/diagnose",
            json={"query": "检查 order-service"},
        )

    assert response.status_code == 500
    assert response.json() == {"detail": "Agent diagnosis failed"}
    assert "traceback" not in response.text.lower()
    assert "sensitive internal failure" not in response.text
    logger.exception.assert_called_once_with("Agent diagnosis failed")
