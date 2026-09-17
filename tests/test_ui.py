from unittest.mock import Mock, patch

import httpx

from app.ui import diagnose_via_api


def test_diagnose_via_api_returns_answer_and_ordered_tool_trace():
    response = Mock(status_code=200)
    response.json.return_value = {
        "status": "success",
        "query": "order-service 最近很慢",
        "answer": "内存使用率较高，需要继续确认。",
        "tool_calls": [
            "get_service_status",
            "get_cpu_usage",
            "get_memory_usage",
        ],
    }

    with patch("app.ui.httpx.post", return_value=response) as post:
        answer, tool_trace = diagnose_via_api(
            "order-service 最近很慢",
            api_base_url="http://test-api:8000",
        )

    assert answer == "内存使用率较高，需要继续确认。"
    assert tool_trace == (
        "1. `get_service_status`\n"
        "2. `get_cpu_usage`\n"
        "3. `get_memory_usage`"
    )
    post.assert_called_once_with(
        "http://test-api:8000/api/v1/diagnose",
        json={"query": "order-service 最近很慢"},
        timeout=180.0,
    )


def test_diagnose_via_api_rejects_empty_input_without_http_call():
    with patch("app.ui.httpx.post") as post:
        answer, tool_trace = diagnose_via_api("   ")

    assert answer == "请输入故障描述。"
    assert tool_trace == "未调用额外工具。"
    post.assert_not_called()


def test_diagnose_via_api_handles_connection_error():
    request = httpx.Request("POST", "http://127.0.0.1:8000/api/v1/diagnose")

    with patch(
        "app.ui.httpx.post",
        side_effect=httpx.ConnectError("connection failed", request=request),
    ):
        answer, tool_trace = diagnose_via_api("检查 order-service")

    assert answer == "无法连接诊断 API，请确认 FastAPI 服务已启动。"
    assert tool_trace == "未调用额外工具。"


def test_diagnose_via_api_handles_http_500_without_leaking_traceback():
    response = Mock(status_code=500)
    response.json.return_value = {
        "detail": "Agent diagnosis failed",
        "traceback": "sensitive traceback",
    }

    with patch("app.ui.httpx.post", return_value=response):
        answer, tool_trace = diagnose_via_api("检查 order-service")

    assert answer == "诊断请求失败，请稍后重试。"
    assert tool_trace == "未调用额外工具。"
    assert "traceback" not in answer.lower()
    assert "sensitive" not in answer.lower()
