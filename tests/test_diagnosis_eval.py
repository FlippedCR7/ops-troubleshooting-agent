from evaluation.diagnose import grade, samples


def trace(text, names=(), service="order-service", finish="stop"):
    calls = [{"name":name, "args":{"service_name":service}} for name in names]
    return dict(answer=text, rounds=[dict(requested=calls, finish=finish)],
                events=[dict(result={"service":service}, **c) for c in calls])


def test_guessed_numbers_are_not_observations():
    question = samples()[0]
    for names in [[], ["query_logs"], ["get_memory_usage"]]:
        assert not grade(question, trace("92% OOM", names))["pass_check"]


def test_target_mismatch_and_truncation_fail():
    question = samples()[0]
    names = ["get_memory_usage", "query_logs"]
    assert grade(question, trace("92% OOM", names))["pass_check"]
    assert not grade(question, trace("92% OOM", names, service="unknown"))["pass_check"]
    assert not grade(question, trace("92% OOM", names, finish="length"))["pass_check"]


def test_ambiguity_requires_clarification_before_calling_tools():
    question = samples()[4]
    assert grade(question, trace("请提供服务名"))["pass_check"]
    assert not grade(question, trace("请提供服务名", ["get_cpu_usage"]))["pass_check"]


def test_distinguish_duplicate_from_extra_request():
    row = samples()[0]
    rec = trace("92% OOM", ["get_memory_usage", "query_logs", "query_logs"])
    assert grade(row, rec)["duplicates"] == 1
    assert grade(row, rec)["requests"] == 3
