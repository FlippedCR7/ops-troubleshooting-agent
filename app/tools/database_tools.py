"""
数据库状态模拟工具。

V1 阶段从本地 JSON 文件读取模拟数据库监控数据。
"""

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATABASE_DATA_FILE = PROJECT_ROOT / "data" / "mock_database.json"


def load_database_data() -> dict:
    """
    加载模拟数据库状态数据。
    """
    with open(DATABASE_DATA_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def query_database_status(service_name: str) -> dict:
    """
    查询指定服务对应数据库的状态。

    Args:
        service_name: 服务名称。

    Returns:
        数据库运行状态、连接数和平均查询时间。
    """
    data = load_database_data()

    database_info = data.get(service_name)

    if database_info is None:
        return {
            "service": service_name,
            "error": "database information not found",
        }

    connections_used = database_info["connections_used"]
    connections_max = database_info["connections_max"]

    connection_usage_ratio = connections_used / connections_max

    if connection_usage_ratio >= 0.9:
        connection_status = "high"
    else:
        connection_status = "normal"

    return {
        "service": service_name,
        "database": database_info["database"],
        "status": database_info["status"],
        "connections_used": connections_used,
        "connections_max": connections_max,
        "connection_status": connection_status,
        "average_query_time_ms": database_info["average_query_time_ms"],
    }


if __name__ == "__main__":
    print(query_database_status("order-service"))
    print(query_database_status("user-service"))
    print(query_database_status("abc-service"))