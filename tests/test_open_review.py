"""No live API calls. Verify the published open diagnosis comparison."""
import pytest

from evaluation.review_open import compare, load_runs, summarize


def test_open_report_matches_archived_trials():
    groups = load_runs()
    for label, expected in {
        "before": (8, 6, 28, 38, 48982),
        "after": (8, 3, 27, 38, 46232),
        "extra": (4, 2, 14, 20, 24863),
        "current": (12, 5, 41, 58, 71095),
        "compact": (12, 10, 26, 28, 31061),
    }.items():
        totals = summarize(groups[label])
        assert tuple(totals[k] for k in ("n", "passed", "turns", "requests", "total")) == expected
    assert compare(groups["current"], groups["compact"]) == {
        "gained": ["01", "02", "04", "05", "11", "12"],
        "lost": ["10"],
        "token_reduction": "56.3%",
    }


def test_open_review_rejects_mismatched_questions():
    with pytest.raises(ValueError, match="Pairing"):
        compare([{"id": "01"}], [{"id": "02"}])


def test_new_questions_use_verified_default_and_budget():
    from app.agent.prompts import SYSTEM_PROMPT
    from evaluation.diagnose import HERE

    records = load_runs()["holdout"]
    assert SYSTEM_PROMPT == (HERE / "compact_prompt.txt").read_text(encoding="utf8")
    assert [r["id"] for r in records] == ["13", "14", "15", "16", "17", "18"]
    totals = summarize(records)
    assert (totals["passed"], totals["turns"], totals["total"]) == (6, 14, 17024)
    assert not records[0]["events"]
    assert any(e["name"] == "query_database_status" for e in records[1]["events"])
    assert any(e["name"] == "get_memory_usage" for e in records[-1]["events"])
