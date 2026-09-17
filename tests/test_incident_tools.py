from app.tools.incident_tools import normalize_concepts, search_incident_cases
from app.tools.tool_registry import TOOLS, TOOL_MAP


def test_oom_query_returns_oom_case():
    result = search_incident_cases("OutOfMemoryError Full GC")

    assert result["count"] > 0
    assert result["cases"][0]["id"] == "INC-001"
    assert "oom" in result["cases"][0]["matched_keywords"]
    assert "full_gc" in result["cases"][0]["matched_keywords"]
    slow_query_case = next(
        (case for case in result["cases"] if case["id"] == "INC-003"),
        None,
    )
    assert slow_query_case is None


def test_database_connection_query_returns_connection_pool_case():
    result = search_incident_cases("database connection pool")

    assert result["count"] > 0
    assert result["cases"][0]["id"] == "INC-002"


def test_query_without_match_returns_empty_cases():
    result = search_incident_cases("quantum teleportation")

    assert result == {
        "query": "quantum teleportation",
        "count": 0,
        "cases": [],
    }


def test_results_are_sorted_by_score_descending():
    result = search_incident_cases("database connection latency timeout")
    scores = [case["score"] for case in result["cases"]]

    assert scores == sorted(scores, reverse=True)


def test_search_returns_at_most_three_cases():
    result = search_incident_cases(
        "service database cpu timeout latency request memory"
    )

    assert result["count"] == 3
    assert len(result["cases"]) == 3


def test_result_contains_matched_keywords():
    result = search_incident_cases("database connection")

    assert result["cases"][0]["matched_keywords"]
    assert "database" in result["cases"][0]["matched_keywords"]
    assert "connection" in result["cases"][0]["matched_keywords"]


def test_incident_search_tool_is_registered():
    assert "search_incident_cases" in TOOL_MAP
    assert TOOL_MAP["search_incident_cases"] in TOOLS


def test_chinese_database_concepts_recall_relevant_cases():
    result = search_incident_cases("数据库连接池耗尽 慢查询")
    cases_by_id = {case["id"]: case for case in result["cases"]}

    assert "INC-002" in cases_by_id
    assert "db_connection_pool" in cases_by_id["INC-002"]["matched_keywords"]
    assert "INC-003" in cases_by_id
    assert "slow_query" in cases_by_id["INC-003"]["matched_keywords"]


def test_chinese_cpu_and_timeout_concepts_are_recognized():
    result = search_incident_cases("CPU高 timeout")
    cases_by_id = {case["id"]: case for case in result["cases"]}

    assert "high_cpu" in cases_by_id["INC-004"]["matched_keywords"]
    assert "timeout" in cases_by_id["INC-005"]["matched_keywords"]


def test_chinese_and_english_aliases_normalize_to_same_concepts():
    assert normalize_concepts("内存溢出 Full GC") == normalize_concepts(
        "OutOfMemoryError GC overhead"
    ) == {"oom", "full_gc"}
    assert normalize_concepts("连接池耗尽 慢查询") == normalize_concepts(
        "connection pool exhausted slow query"
    ) == {"db_connection_pool", "slow_query"}
