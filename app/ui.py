"""Ops Troubleshooting Agent 的 Gradio Demo UI。"""

import os

import gradio as gr
import httpx


DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"
DIAGNOSE_PATH = "/api/v1/diagnose"


def format_tool_trace(tool_calls: list[str]) -> str:
    """按 API 返回顺序格式化 Agent 工具调用路径。"""
    if not tool_calls:
        return "未调用额外工具。"

    return "\n".join(
        f"{index}. `{tool_name}`"
        for index, tool_name in enumerate(tool_calls, start=1)
    )


def diagnose_via_api(
    query: str,
    api_base_url: str | None = None,
) -> tuple[str, str]:
    """通过 FastAPI 调用 Agent，并返回报告与调查路径。"""
    normalized_query = query.strip()
    if not normalized_query:
        return "请输入故障描述。", "未调用额外工具。"

    base_url = api_base_url or os.getenv(
        "OPS_API_BASE_URL",
        DEFAULT_API_BASE_URL,
    )
    url = f"{base_url.rstrip('/')}{DIAGNOSE_PATH}"

    try:
        response = httpx.post(
            url,
            json={"query": normalized_query},
            timeout=180.0,
        )
    except httpx.RequestError:
        return (
            "无法连接诊断 API，请确认 FastAPI 服务已启动。",
            "未调用额外工具。",
        )

    if response.status_code != 200:
        return "诊断请求失败，请稍后重试。", "未调用额外工具。"

    try:
        result = response.json()
    except ValueError:
        return "诊断请求失败，请稍后重试。", "未调用额外工具。"

    answer = result.get("answer", "诊断 API 未返回报告。")
    tool_trace = format_tool_trace(result.get("tool_calls", []))
    return answer, tool_trace


def build_demo() -> gr.Blocks:
    """构建 Gradio Blocks 页面。"""
    with gr.Blocks(title="智能运维故障排查 Agent") as demo:
        gr.Markdown("# 智能运维故障排查 Agent")
        gr.Markdown(
            "输入服务故障现象，Agent 会自主选择系统指标、日志、数据库和"
            "历史案例等工具进行排查。"
        )

        query = gr.Textbox(
            label="故障描述",
            placeholder="请描述服务和故障现象",
            lines=4,
        )
        diagnose_button = gr.Button("开始排查", variant="primary")
        report = gr.Markdown(label="诊断报告")
        tool_trace = gr.Markdown(label="Agent 调查路径")

        diagnose_button.click(
            fn=diagnose_via_api,
            inputs=query,
            outputs=[report, tool_trace],
        )

        gr.Examples(
            examples=[
                ["order-service 最近响应很慢，帮我排查一下"],
                ["user-service 最近经常 timeout，帮我排查一下"],
                ["payment-service 目前运行情况怎么样？帮我检查一下有没有明显异常。"],
            ],
            inputs=query,
        )

    return demo


if __name__ == "__main__":
    build_demo().launch(
        server_name="127.0.0.1",
        server_port=7860,
    )
