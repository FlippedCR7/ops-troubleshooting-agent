"""Real-model comparison with a locked rubric. Offline scoring unless --live."""
import argparse
import csv
import io
import json
import re
import statistics
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlparse

from evaluation.live import HERE, Model, Observed, execute

HISTORY = "search_incident_cases"
CAUTION = r"不足|无法|不能|尚无|不支持|不确定|不够|未能|并不能|不代表|不能排除|不能确认|缺少|不能判断|没有足够|待确认"


def samples():
    with (HERE/"diagnosis.psv").open(encoding="utf8") as f:
        return [dict(r, required="", terms="", fault="") for r in csv.DictReader(f, delimiter="|")]


def grade(row, rec):
    kind = row["kind"]
    calls = [c for r in rec["rounds"] for c in r["requested"]]
    live = [c for c in calls if c["name"] != HISTORY]
    target = all(c["args"].get("service_name") == row["service"] for c in live)
    answer = rec["answer"].lower()
    ok = bool(answer.strip() and rec["rounds"] and not rec.get("error")
              and rec["rounds"][-1]["finish"] == "stop")
    events = rec["events"]
    evidence = {e["name"] for e in events if e.get("result") and "error" not in e["result"]}
    cautious = bool(re.search(CAUTION, answer))
    if kind in ("heap","leak"):
        tools = {"query_logs","get_memory_usage"} <= evidence
        facts = "92" in answer and bool(re.search("oom|outofmemory|堆内存|堆空间", answer))
        if kind == "leak":
            facts = facts and cautious and "泄漏" in answer
    elif kind == "db":
        tools = "query_database_status" in evidence
        facts = "96" in answer and bool(re.search(r"1450|1[.]45|1,450", answer))
    elif kind == "healthy":
        tools = "get_service_status" in evidence
        facts = "180" in answer and bool(re.search("运行|running|正常", answer))
    elif kind == "missing":
        tools = bool(live) and any("not found" in e.get("result",{}).get("error","") for e in events)
        facts = bool(re.search("找不到|未找到|不存在|未查到|未查询到|无法|未发现|not found|查不到",answer))
    elif kind == "clarify":
        tools = not calls
        facts = bool(re.search("服务|系统名|应用名",answer) and re.search("请|提供|需要|哪个|告知|明确|补充",answer))
    elif kind == "trend":
        tools = bool(evidence & {"get_cpu_usage","get_memory_usage","query_logs"})
        facts = cautious and bool(re.search("趋势|时间|历史|小时|持续|单点",answer))
    else:
        raise ValueError(kind)
    keys = [(c["name"], json.dumps(c["args"],sort_keys=True)) for c in calls]
    # Flag unsupported certainty for manual review. Absence of a match does not prove grounding.
    review = re.search(r"(?:肯定|确定|必然|一定)(?:是|存在|发生|导致)|持续高负载|频繁(?:超时|发生)",answer)
    return dict(review=bool(review), pass_check=bool(ok and target and tools and facts), complete=ok,
                tools=tools, facts=facts, target=target, duplicates=len(keys)-len(set(keys)),
                requests=len(calls), history=sum(c["name"]==HISTORY for c in calls))


def report(records):
    gold = {r["id"]:r for r in samples()}
    metrics = Counter()
    for r in records:
        g = grade(gold[r["id"]], r)
        metrics.update(g)
        print(r["id"], int(g["pass_check"]), len(r["rounds"]), [e["name"] for e in r["events"]],
              [k for k in ("complete","tools","target","facts") if not g[k]])
    turns = [t for r in records for t in r["rounds"]]
    print(dict(metrics), len(turns), [sum(t["usage"][k] for t in turns)
          for k in ("input_tokens","output_tokens")],
          "median seconds",statistics.median(r["seconds"] for r in records))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", choices=["before","after","extra","compact","holdout"])
    parser.add_argument("--read", type=Path)
    args = parser.parse_args()
    if not args.live:
        if args.read:
            report([json.loads(s) for s in args.read.read_text(encoding="utf8").splitlines()])
        else:
            parser.print_help()
        return
    from app.agent import nodes, runner
    from app.services.llm_client import get_llm
    model = get_llm(max_retries=0) if args.live == "holdout" else get_llm()
    endpoint = urlparse(str(model.root_client.base_url))
    if (endpoint.scheme, endpoint.hostname, model.model_name) != (
            "https","api.deepseek.com","deepseek-v4-flash"):
        raise ValueError("Unexpected endpoint")
    jobs = samples()
    if args.live == "holdout":
        jobs = jobs[12:18]
        if [q["id"] for q in jobs] != ["13","14","15","16","17","18"]:
            raise ValueError("Unexpected holdout questions")
    elif args.live == "extra":
        jobs = jobs[8:12]
    elif args.live == "compact":
        jobs = jobs[:12]
    else:
        jobs = jobs[:8]
    bound = model.bind_tools(nodes.TOOLS, tool_choice="auto")
    folder = HERE/"runs"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    tools = {n:Observed(t) for n,t in nodes.TOOL_MAP.items()}
    records = []

    def trial(row):
        rec = execute(row)
        for k in ["required","fault","arguments","passed","selection"]:
            rec.pop(k)
        rec["checks"] = grade(row, rec)
        return rec

    with ExitStack() as limits, patch.object(nodes,"TOOL_MAP",tools), patch.object(nodes,"_llm_with_tools",Model(bound)), \
            redirect_stdout(io.StringIO()):
        # Only disable the new early stop in the baseline. Both use the same 4-turn evaluator cap.
        if args.live == "before":
            limits.enter_context(patch.object(nodes, "MAX_STALLED_ROUNDS", 99))
            limits.enter_context(patch.object(nodes, "MAX_TOOL_ROUNDS", 99))
        if args.live in ("compact", "holdout"):
            candidate = (HERE/"compact_prompt.txt").read_text(encoding="utf8")
            limits.enter_context(patch.object(runner, "SYSTEM_PROMPT", candidate))
        else:
            original = HERE / "runs" / "20261223T141020699459Z" / "prompt.txt"
            limits.enter_context(patch.object(runner, "SYSTEM_PROMPT", original.read_text(encoding="utf8")))
        first = trial(jobs[0])
        if not first["rounds"]:
            raise SystemExit(first.get("error"))
        folder.mkdir(parents=True)
        (folder/"prompt.txt").write_text(runner.SYSTEM_PROMPT, encoding="utf8")
        with (folder/(args.live+".jsonl")).open("x", encoding="utf8") as f:
            def save(rec):
                records.append(rec)
                print(json.dumps(rec, ensure_ascii=False), file=f, flush=True)
            save(first)
            with ThreadPoolExecutor(max_workers=3) as pool:
                for rec in pool.map(trial, jobs[1:]):
                    save(rec)
    print(folder)
    report(records)


if __name__ == "__main__":
    main()
