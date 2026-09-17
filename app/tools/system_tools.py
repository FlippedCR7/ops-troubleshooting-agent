"""
系统状态模拟工具。

V1 阶段暂时不连接真实服务器，
而是从本地 JSON 文件读取模拟监控数据。
"""

import json
from pathlib import Path


# 当前项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# 模拟系统数据文件
DATA_FILE = PROJECT_ROOT / "data" / "mock_system_data.json"


def load_system_data() -> dict:
    """
    从 JSON 文件加载模拟系统数据。
    """
    with open(DATA_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def get_cpu_usage(service_name: str) -> dict:
    """
    获取指定服务的 CPU 使用率。
    """
    data = load_system_data()

    service = data.get(service_name)

    if service is None:
        return {
            "service": service_name,
            "error": "service not found",
        }

    cpu_usage = service["cpu_usage"]

    return {
        "service": service_name,
        "cpu_usage": cpu_usage,
        "status": "high" if cpu_usage >= 80 else "normal",
    }


def get_memory_usage(service_name: str) -> dict:
    """
    获取指定服务的内存使用率。
    """
    data = load_system_data()

    service = data.get(service_name)

    if service is None:
        return {
            "service": service_name,
            "error": "service not found",
        }

    memory_usage = service["memory_usage"]

    return {
        "service": service_name,
        "memory_usage": memory_usage,
        "status": "high" if memory_usage >= 80 else "normal",
    }


def get_service_status(service_name: str) -> dict:
    """
    获取指定服务的运行状态和响应时间。
    """
    data = load_system_data()

    service = data.get(service_name)

    if service is None:
        return {
            "service": service_name,
            "error": "service not found",
        }

    return {
        "service": service_name,
        "status": service["status"],
        "response_time_ms": service["response_time_ms"],
    }


if __name__ == "__main__":
    print(get_cpu_usage("user-service"))
    print(get_memory_usage("payment-service"))
    print(get_service_status("abc-service"))