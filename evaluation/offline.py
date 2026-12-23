"""No API calls. Exercise actual tool node with scripted tool faults."""
import io
import json
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage
from app.agent import nodes
from app.tools.incident_tools import search_incident_cases

INCIDENTS = [
    ["Java heap space", "内存溢出", "Full GC overhead", "堆内存耗尽"],
    ["connection pool exhausted", "连接池耗尽", "无法借用数据库连接", "数据库连接池满"],
    ["slow query", "慢查询", "SQL执行太慢", "慢 SQL"],
    ["high CPU", "CPU 使用率高", "处理器负载过高", "CPU占用率高"],
    ["request timeout", "请求超时", "deadline exceeded", "timed out"],
    ["service process stopped", "服务进程停止", "进程意外退出", "service terminated"],
]


def call(i, name, service):
    return {"name":name, "args":{"service_name":service}, "id":str(i)}


def step(calls, keys):
    output = nodes.tools_node({"messages":[AIMessage(content="", tool_calls=calls)],
                               "executed_tool_keys":keys})
    assert [m.tool_call_id for m in output["messages"]] == [c["id"] for c in calls]
    return [json.loads(m.content) for m in output["messages"]], output["executed_tool_keys"]


def benchmark():
    counts = dict(recovered=0, persistent_error=0, duplicate_blocked=0,
                  other_continued=0, over_budget_blocked=0, next_round=0)
    services = ["order-service","user-service","payment-service"]
    names = ["get_cpu_usage","get_memory_usage","get_service_status","query_database_status","query_logs"]
    with redirect_stdout(io.StringIO()):
        for i, name in enumerate(names):
            for service in services:
                calls = [call(j, names[(i+j)%len(names)], service) for j in range(3)]
                good = {"status":"ok"}
                tools = {c["name"]: Mock() for c in calls}
                for t in tools.values():
                    t.invoke.return_value = good
                primary = tools[name].invoke
                with patch.object(nodes,"TOOL_MAP",tools):
                    primary.side_effect = [TimeoutError("temporary"),good]
                    data, _ = step(calls[:1],set())
                    counts["recovered"] += data[0] == good
                    primary.side_effect = TimeoutError("persistent")
                    data, keys = step(calls,set())
                    counts["persistent_error"] += data[0].get("error_type") == "TimeoutError"
                    counts["other_continued"] += data[1] == good
                    counts["over_budget_blocked"] += data[2].get("reason") == "per-round tool budget exceeded"
                    before = primary.call_count
                    more, _ = step([calls[0],calls[2]], keys)
                    counts["duplicate_blocked"] += (primary.call_count == before and
                        more[0].get("reason") == "duplicate tool call")
                    counts["next_round"] += more[1] == good
    ranks = []
    for i, queries in enumerate(INCIDENTS, 1):
        for q in queries:
            matches = [c["id"] for c in search_incident_cases(q)["cases"]]
            ranks.append(dict(query=q, expected=f"INC-{i:03}", actual=matches))
    return dict(n=15, counts=counts, top1=sum(r["actual"][:1]==[r["expected"]] for r in ranks),
                top3=sum(r["expected"] in r["actual"] for r in ranks), ranks=ranks)


if __name__ == "__main__":
    print(json.dumps(benchmark(), ensure_ascii=False, indent=2))
