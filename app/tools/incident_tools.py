"""历史故障案例查询工具。"""

import json
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INCIDENT_DATA_FILE = PROJECT_ROOT / "data" / "historical_incidents.json"

CONCEPT_ALIASES = {
    "oom": [
        "outofmemoryerror",
        "out of memory",
        "java heap space",
        "内存溢出", "堆内存耗尽", "内存不足",
        "oom",
    ],
    "service_down": [
        "service down", "process stopped", "服务进程停止",
        "进程意外退出", "服务宕机", "服务不可用",
    ],
    "full_gc": [
        "full gc overhead",
        "gc overhead",
        "full gc",
    ],
    "db_connection_pool": [
        "connection pool exhausted",
        "connection pool",
        "连接池耗尽", "无法借用数据库连接",
        "连接池",
    ],
    "slow_query": [
        "slow query",
        "slow sql",
        "慢查询", "sql执行太慢", "sql 执行缓慢",
        "慢 sql",
    ],
    "high_cpu": [
        "cpu usage high",
        "high cpu",
        "cpu high",
        "cpu 使用率高",
        "cpu高", "cpu占用率高", "处理器负载过高",
    ],
    "timeout": [
        "request timeout",
        "timed out",
        "timeout",
        "超时", "deadline exceeded",
    ],
}

FALLBACK_STOP_WORDS = {
    "error",
    "errors",
    "full",
    "high",
    "request",
    "requests",
    "service",
    "status",
    "usage",
}


def load_incident_cases() -> list[dict]:
    """加载本地模拟历史故障案例。"""
    with open(INCIDENT_DATA_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def normalize_concepts(text: str) -> set[str]:
    """把中英文同义表达归一化为可比较的故障概念。"""
    normalized_text = " ".join(text.lower().split())

    return {
        concept
        for concept, aliases in CONCEPT_ALIASES.items()
        if any(
            (re.search(r"(?<![a-z0-9])oom(?![a-z0-9])", normalized_text)
             if alias == "oom" else alias in normalized_text)
            for alias in aliases
        )
    }


def _fallback_terms(text: str, concepts: set[str]) -> set[str]:
    """提取未被概念覆盖的、有区分度的简单文本词项。"""
    concept_aliases = {
        alias
        for concept in concepts
        for alias in CONCEPT_ALIASES[concept]
    }

    return {
        term
        for term in re.findall(r"[\w.-]+", text.lower())
        if len(term) >= 3
        and term not in FALLBACK_STOP_WORDS
        and term not in concept_aliases
    }


def search_incident_cases(query: str) -> dict:
    """使用概念归一化和有限关键词匹配查询历史故障案例。"""
    normalized_query = query.lower().strip()
    query_concepts = normalize_concepts(normalized_query)
    query_terms = _fallback_terms(normalized_query, query_concepts)
    matches = []

    for case in load_incident_cases():
        searchable_values = [
            case["title"],
            case["category"],
            *case["symptoms"],
            *case["keywords"],
        ]
        searchable_text = " ".join(searchable_values).lower()
        case_concepts = normalize_concepts(searchable_text)
        matched_concepts = query_concepts & case_concepts
        matched_terms = {
            term for term in query_terms if term in searchable_text
        }

        if not matched_concepts and not matched_terms:
            continue

        matched_keywords = sorted(matched_concepts) + sorted(matched_terms)

        # Prefer the main incident topic over an incidental symptom.
        topic = normalize_concepts(case["title"] + " " + case["category"])
        topic_bonus = 2 * len(matched_concepts & topic)
        matches.append(
            {
                "id": case["id"],
                "title": case["title"],
                "service": case["service"],
                "category": case["category"],
                "root_cause": case["root_cause"],
                "resolution": case["resolution"],
                "score": len(matched_concepts) * 10 + len(matched_terms) + topic_bonus,
                "matched_keywords": matched_keywords,
            }
        )

    matches.sort(key=lambda case: (-case["score"], case["id"]))
    top_cases = matches[:3]

    return {
        "query": query,
        "count": len(top_cases),
        "cases": top_cases,
    }
