from evaluation.replay import check


def test_archived_model_calls_preserve_execution_results_and_protocol():
    rows = check()
    assert sorted(row["id"] for row in rows) == [f"{i:02}" for i in range(1,11)]
    for row in rows:
        assert row["events_match"] and row["ids_match"] and row["finished"], row
