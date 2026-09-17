"""手动观察 LLM Tool Call 的教学实验脚本。

该脚本会调用真实模型，仅在直接执行时运行；导入模块不会发起请求。
"""

import json

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from app.services.llm_client import get_llm
from app.tools.tool_registry import TOOLS, TOOL_MAP


def main() -> None:
    """运行两轮真实 LLM/Tool Call 实验。"""
    llm_with_tools = get_llm().bind_tools(TOOLS, tool_choice="auto")
    messages = [
        SystemMessage(
            content=(
                "你是一个智能运维故障排查 Agent。"
                "你必须基于真实工具结果进行判断，不要凭空猜测故障原因。"
                "如果当前证据不足，可以继续调用工具。"
                "如果已有足够证据，则停止调用工具并给出诊断。"
                "诊断时要说明故障现象、证据、可能根因和处理建议。"
            )
        ),
        HumanMessage(content="order-service 最近响应很慢，帮我排查一下。"),
    ]

    response = llm_with_tools.invoke(messages)
    print("========== 第一轮 LLM ==========")
    print("\n模型回复：")
    print(response.content)
    print("\nTool Calls：")
    print(response.tool_calls)
    print("\nToken 使用：")
    print(response.usage_metadata)
    messages.append(response)

    print("\n========== Tool 执行 ==========")
    for tool_call in response.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        tool_call_id = tool_call["id"]
        print(f"\n调用工具：{tool_name}")
        print(f"参数：{tool_args}")

        tool = TOOL_MAP.get(tool_name)
        result = (
            {"error": f"unknown tool: {tool_name}"}
            if tool is None
            else tool.invoke(tool_args)
        )
        print(f"执行结果：{result}")
        messages.append(
            ToolMessage(
                content=json.dumps(result, ensure_ascii=False),
                tool_call_id=tool_call_id,
            )
        )

    second_response = llm_with_tools.invoke(messages)
    print("\n========== 第二轮 LLM ==========")
    print("\n模型回复：")
    print(second_response.content)
    print("\n新的 Tool Calls：")
    print(second_response.tool_calls)
    print("\nToken 使用：")
    print(second_response.usage_metadata)


if __name__ == "__main__":
    main()
