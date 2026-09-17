"""早期手写 Agent Loop 的教学实现。

当前正式运行入口是 ``runner.py`` 与 LangGraph ``graph.py``；
FastAPI 和 Gradio 均不使用本模块。

最小可运行 Agent Loop：

实现：
Decision -> Action -> Observation -> Decision

当前版本增加：
1. 每轮 Tool Budget
2. 重复工具调用保护
3. 安全执行上限
4. 证据与推断分离
"""

import json

from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from app.services.llm_client import get_llm
from app.tools.tool_registry import TOOLS, TOOL_MAP


# 每一轮最多真正执行多少个新工具。
# 注意：这不是整个 Agent 的总工具调用限制。
MAX_TOOLS_PER_ROUND = 2

# 最后的安全保险。
# 正常情况下应由 Agent 自己提前停止。
SAFETY_LIMIT = 8


SYSTEM_PROMPT = """
你是一个智能运维故障排查 Agent。

你的任务是根据用户描述和真实工具结果，
逐步收集证据并完成故障排查。

【核心原则】

1. 所有自然语言回复使用中文。

2. 不要凭空猜测故障原因。

3. 当前证据不足时，可以调用工具继续调查。

4. 每一轮应该优先选择最有价值的少量工具，
   不要为了“全面”一次性扫描所有工具。

5. 每轮最多申请 2 个最值得调用的工具。

6. 获得新的工具结果以后，
   根据这些新证据重新判断下一步，
   不要提前把整个排查路线一次性规划完。

7. 不要重复调用已经获得有效结果的相同工具，
   除非有明确理由认为数据可能发生变化。

8. 当已有足够证据支持可靠判断时，
   停止调用工具并输出最终诊断。

【证据约束】

必须区分：

直接证据：
工具真实返回的数据或日志。

推断：
基于直接证据进行的合理分析。

不能把推断描述成已经被证实的事实。

例如：

如果日志出现 OutOfMemoryError，
可以判断存在 JVM 堆内存耗尽。

但是不能仅凭 OOM 就断言：
“确定存在内存泄漏”。

应该表达为：
“内存泄漏、堆配置不足等均可能导致该现象，
当前证据不足以确认更深层原因。”

同样：

如果当前数据库指标正常，
应该说：
“当前数据库指标未发现明显异常”。

不要说：
“已经排除数据库问题”。

【置信度】

置信度只能使用：

高
中
低

不要自行生成 80%、90% 等假精确数字。

【最终报告】

如果证据已经足够，输出：

一、故障现象

二、直接证据
只列出工具实际返回的事实。

三、可能根因
明确区分已经确认的现象与进一步推断。

四、置信度
只能为 高 / 中 / 低，并解释原因。

五、处理建议
建议必须与当前证据相对应。

六、仍需确认的信息
如果存在不能确定的更深层原因，要明确说明。
"""


def make_tool_key(tool_name: str, tool_args: dict) -> str:
    """
    为一次 Tool Call 生成唯一标识。

    用于判断同一个工具 + 同样参数是否已经执行过。
    """
    args_text = json.dumps(
        tool_args,
        ensure_ascii=False,
        sort_keys=True,
    )

    return f"{tool_name}:{args_text}"


def run_agent(user_query: str) -> str:
    """
    执行一次智能运维故障排查。

    Agent 自主决定：
    - 调用哪些工具
    - 是否继续调查
    - 什么时候结束

    程序负责：
    - Tool Budget
    - 防止重复调用
    - 安全上限
    """

    llm = get_llm()

    llm_with_tools = llm.bind_tools(
        TOOLS,
        tool_choice="auto",
    )

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_query),
    ]

    # 保存已经真正执行过的 Tool Call。
    executed_tool_keys = set()

    for step in range(1, SAFETY_LIMIT + 1):

        print(f"\n========== Agent 第 {step} 轮 ==========")

        response = llm_with_tools.invoke(messages)

        messages.append(response)

        print("\n模型回复：")
        print(response.content)

        print("\nTool Calls：")
        print(response.tool_calls)

        print("\nToken 使用：")
        print(response.usage_metadata)

        # 没有请求任何工具，说明 Agent 主动决定结束。
        if not response.tool_calls:

            print("\nAgent 判断当前证据已经足够，结束排查。")

            return response.content

        print("\n开始执行工具：")

        executed_this_round = 0

        for tool_call in response.tool_calls:

            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_call_id = tool_call["id"]

            tool_key = make_tool_key(
                tool_name=tool_name,
                tool_args=tool_args,
            )

            # =========================
            # 情况 1：重复调用
            # =========================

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

                messages.append(
                    ToolMessage(
                        content=json.dumps(
                            result,
                            ensure_ascii=False,
                        ),
                        tool_call_id=tool_call_id,
                    )
                )

                continue

            # =========================
            # 情况 2：超过本轮 Tool Budget
            # =========================

            if executed_this_round >= MAX_TOOLS_PER_ROUND:

                result = {
                    "status": "not_executed",
                    "reason": "per-round tool budget exceeded",
                    "message": (
                        "本轮已经达到工具执行预算。"
                        "请先根据当前已获得的新证据重新判断，"
                        "如果下一轮仍然有必要，可以再次申请该工具。"
                    ),
                }

                print(f"\n本轮暂不执行：{tool_name}")
                print("原因：达到本轮 Tool Budget")

                messages.append(
                    ToolMessage(
                        content=json.dumps(
                            result,
                            ensure_ascii=False,
                        ),
                        tool_call_id=tool_call_id,
                    )
                )

                continue

            # =========================
            # 情况 3：正常执行
            # =========================

            tool = TOOL_MAP.get(tool_name)

            if tool is None:

                result = {
                    "status": "error",
                    "error": f"unknown tool: {tool_name}",
                }

            else:

                result = tool.invoke(tool_args)

                executed_tool_keys.add(tool_key)

                executed_this_round += 1

            print(f"\n工具：{tool_name}")
            print(f"参数：{tool_args}")
            print(f"结果：{result}")

            messages.append(
                ToolMessage(
                    content=json.dumps(
                        result,
                        ensure_ascii=False,
                    ),
                    tool_call_id=tool_call_id,
                )
            )

    return (
        "达到安全执行上限。"
        "当前证据仍不足以完成可靠诊断，"
        "建议人工介入或提供更多监控信息。"
    )


if __name__ == "__main__":

    final_result = run_agent(
        "order-service 最近响应很慢，帮我排查一下。"
    )

    print("\n========== 最终结果 ==========")
    print(final_result)
