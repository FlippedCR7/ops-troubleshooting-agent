"""
日志查询模拟工具。

V1 阶段从本地 JSON 文件读取模拟服务日志。
"""

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

LOG_DATA_FILE = PROJECT_ROOT / "data" / "mock_logs.json"


def load_log_data() -> dict:
    """
    加载模拟日志数据。
    """
    with open(LOG_DATA_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def query_logs(service_name: str) -> dict:
    """
    查询指定服务的日志。

    Args:
        service_name: 服务名称。

    Returns:
        服务日志查询结果。
    """
    data = load_log_data()

    logs = data.get(service_name)

    if logs is None:
        return {
            "service": service_name,
            "error": "service logs not found",
        }

    return {
        "service": service_name,
        "log_count": len(logs),
        "logs": logs,
    }


if __name__ == "__main__":
    print(query_logs("order-service"))