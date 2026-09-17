"""LangGraph Agent 节点实现。"""

import json

from langchain_core.messages import ToolMessage

from app.agent.state import AgentState
from app.services.llm_client import get_llm
from app.tools.tool_registry import TOOLS, TOOL_MAP


MAX_TOOLS_PER_ROUND = 2

_llm_with_tools = None


def get_llm_with_tools():
    """首次使用时创建并缓存绑定了工具的 LLM。"""
    global _llm_with_tools

    if _llm_with_tools is None:
        llm = get_llm()
        _llm_with_tools = llm.bind_tools(TOOLS, tool_choice="auto")

    return _llm_with_tools


def make_tool_key(tool_name: str, tool_args: dict) -> str:
    """根据工具名称和参数生成唯一标识。"""
    args_text = json.dumps(tool_args, ensure_ascii=False, sort_keys=True)
    return f"{tool_name}:{args_text}"


def agent_node(state: AgentState) -> dict:
    """调用 LLM，让 Agent 决定调用工具或输出最终答案。"""
    print("\n========== agent_node ==========")
    llm_with_tools = get_llm_with_tools()
    response = llm_with_tools.invoke(state["messages"])

    print("\n模型回复：")
    print(response.content)
    print("\nTool Calls：")
    print(response.tool_calls)
    print("\nToken 使用：")
    print(response.usage_metadata)

    return {"messages": [response]}


def tools_node(state: AgentState) -> dict:
    """执行最新 Tool Calls，并维护工具预算和去重状态。"""
    print("\n========== tools_node ==========")

    last_message = state["messages"][-1]
    tool_calls = last_message.tool_calls
    executed_tool_keys = set(state["executed_tool_keys"])
    tool_messages = []
    executed_this_round = 0

    for tool_call in tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        tool_call_id = tool_call["id"]
        tool_key = make_tool_key(tool_name=tool_name, tool_args=tool_args)

        if tool_key in executed_tool_keys:
            result = {
                "status": "not_executed",
                "reason": "duplicate tool call",
                "message": (
                    "该工具及相同参数已经获得过有效结果，"
                    "请基于已有证据继续判断。"
                ),
            }
            print(f"\n跳过重复工具：{tool_name}")
            print(f"参数：{tool_args}")
        elif executed_this_round >= MAX_TOOLS_PER_ROUND:
            result = {
                "status": "not_executed",
                "reason": "per-round tool budget exceeded",
                "message": (
                    "本轮工具执行预算已经用完。"
                    "请先根据本轮新证据重新判断，"
                    "下一轮如仍有必要可以再次申请该工具。"
                ),
            }
            print(f"\n本轮暂不执行：{tool_name}")
            print("原因：达到 Tool Budget")
        else:
            tool = TOOL_MAP.get(tool_name)
            if tool is None:
                result = {
                    "status": "error",
                    "error": f"unknown tool: {tool_name}",
                }
            else:
                executed_tool_keys.add(tool_key)
                executed_this_round += 1

                try:
                    result = tool.invoke(tool_args)
                except Exception as error:
                    result = {
                        "status": "error",
                        "tool": tool_name,
                        "error_type": type(error).__name__,
                        "message": str(error),
                    }

            print(f"\n工具：{tool_name}")
            print(f"参数：{tool_args}")
            print(f"结果：{result}")

        tool_messages.append(
            ToolMessage(
                content=json.dumps(result, ensure_ascii=False),
                tool_call_id=tool_call_id,
            )
        )

    return {
        "messages": tool_messages,
        "executed_tool_keys": executed_tool_keys,
    }
