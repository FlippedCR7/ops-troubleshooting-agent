"""
Agent 工具注册中心。

这里负责把普通 Python 函数包装成 LLM 可以理解和调用的 Tool。
"""

from langchain_core.tools import StructuredTool

from app.tools.system_tools import (
    get_cpu_usage,
    get_memory_usage,
    get_service_status,
)
from app.tools.log_tools import query_logs
from app.tools.database_tools import query_database_status
from app.tools.incident_tools import search_incident_cases


cpu_tool = StructuredTool.from_function(
    func=get_cpu_usage,
    name="get_cpu_usage",
    description=(
        "查询指定服务当前的 CPU 使用率。"
        "当怀疑服务 CPU 负载过高、计算资源不足或服务响应变慢时使用。"
    ),
)

memory_tool = StructuredTool.from_function(
    func=get_memory_usage,
    name="get_memory_usage",
    description=(
        "查询指定服务当前的内存使用率。"
        "当怀疑内存占用过高、OOM、GC 或服务因内存压力变慢时使用。"
    ),
)

service_status_tool = StructuredTool.from_function(
    func=get_service_status,
    name="get_service_status",
    description=(
        "查询指定服务的运行状态和响应时间。"
        "当需要确认服务是否正常运行、是否存在明显响应延迟时使用。"
    ),
)

log_tool = StructuredTool.from_function(
    func=query_logs,
    name="query_logs",
    description=(
        "查询指定服务最近的日志。"
        "当需要寻找 ERROR、WARN、异常堆栈或其他故障证据时使用。"
    ),
)

database_tool = StructuredTool.from_function(
    func=query_database_status,
    name="query_database_status",
    description=(
        "查询指定服务对应数据库的运行状态、连接池使用情况和平均查询耗时。"
        "当怀疑数据库连接、连接池耗尽或数据库响应缓慢时使用。"
    ),
)

incident_case_tool = StructuredTool.from_function(
    func=search_incident_cases,
    name="search_incident_cases",
    description=(
        "查询历史故障案例。"
        "当当前故障现象已经比较明确、希望参考过去相似事故时使用。"
        "历史案例只提供排查方向和处理经验，不能直接证明当前故障根因。"
    ),
)


TOOLS = [
    cpu_tool,
    memory_tool,
    service_status_tool,
    log_tool,
    database_tool,
    incident_case_tool,
]

TOOL_MAP = {
    tool.name: tool
    for tool in TOOLS
}

if __name__ == "__main__":
    print("Tool name:")
    print(memory_tool.name)

    print("\nTool description:")
    print(memory_tool.description)

    print("\nTool args schema:")
    print(memory_tool.args_schema.model_json_schema())

    print("\nInvoke result:")
    print(memory_tool.invoke({"service_name": "order-service"}))
