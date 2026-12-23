"""Offline paired review of the frozen 2026-12-23 open diagnosis runs."""
import json
from statistics import median

from evaluation.diagnose import HERE, grade, samples

RUNS = {
    "before": ("20261223T140950259480Z", slice(0, 8)),
    "after": ("20261223T141020699459Z", slice(0, 8)),
    "extra": ("20261223T141050120391Z", slice(8, 12)),
    "compact": ("20261223T141149056908Z", slice(0, 12)),
    "holdout": ("20261223T142503279885Z", slice(12, 18)),
}


def load_runs():
    questions = samples()
    groups = {}
    prompts = {}
    for label, (stamp, subset) in RUNS.items():
        folder = HERE / "runs" / stamp
        prompts[label] = (folder / "prompt.txt").read_text(encoding="utf8")
        path = folder / f"{label}.jsonl"
        records = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
        expected = questions[subset]
        if [r["id"] for r in records] != [q["id"] for q in expected]:
            raise ValueError(f"Missing, duplicate or out-of-order samples in {path}")
        for q, rec in zip(expected, records):
            if not 1 <= len(rec["rounds"]) <= 4 or grade(q, rec) != rec["checks"]:
                raise ValueError(f"Unexpected turn count or score drift: {label} {q['id']}")
        groups[label] = records
    if not prompts["before"] == prompts["after"] == prompts["extra"]:
        raise ValueError("Control prompt mismatch")
    if not prompts["holdout"] == prompts["compact"] == (HERE / "compact_prompt.txt").read_text(encoding="utf8"):
        raise ValueError("Candidate prompt mismatch")
    groups["current"] = groups["after"] + groups["extra"]
    return groups


def summarize(records):
    turns = [t for r in records for t in r["rounds"]]
    inputs = sum(t["usage"]["input_tokens"] for t in turns)
    outputs = sum(t["usage"]["output_tokens"] for t in turns)
    return {
        "n": len(records),
        "passed": sum(r["checks"]["pass_check"] for r in records),
        "failed": [r["id"] for r in records if not r["checks"]["pass_check"]],
        "turns": len(turns),
        "requests": sum(r["checks"]["requests"] for r in records),
        "duplicates": sum(r["checks"]["duplicates"] for r in records),
        "input": inputs, "output": outputs, "total": inputs + outputs,
        "median_seconds": round(median(r["seconds"] for r in records), 4),
    }


def compare(left, right):
    if [r["id"] for r in left] != [r["id"] for r in right]:
        raise ValueError("Pairing requires identical question IDs in identical order")
    changes = {"gained": [], "lost": []}
    for a, b in zip(left, right):
        if a["checks"]["pass_check"] != b["checks"]["pass_check"]:
            changes["gained" if b["checks"]["pass_check"] else "lost"].append(a["id"])
    changes["token_reduction"] = f"{1 - summarize(right)['total']/summarize(left)['total']:.1%}"
    return changes


if __name__ == "__main__":
    groups = load_runs()
    for name, group in groups.items():
        print(name, summarize(group))
    for first, second in [("before", "after"), ("current", "compact")]:
        print(first, "->", second, compare(groups[first], groups[second]))
