"""Replay grades and validate snapshots without network or model requests."""
import json
from evaluation.live import HERE, cases, score


def summarize(records):
    rounds = [step for r in records for step in r["rounds"]]
    return dict(n=len(records), exact=sum(r["selection"] for r in records),
                args=sum(r["arguments"] for r in records), passed=sum(r["passed"] for r in records),
                rounds=len(rounds), requested=sum(len(s["requested"]) for s in rounds),
                attempts=sum(len(r["events"]) for r in records),
                inputs=sum(s["usage"]["input_tokens"] for s in rounds),
                outputs=sum(s["usage"]["output_tokens"] for s in rounds))


def review():
    gold = {row["id"]:row for row in cases()}
    for name in ("baseline", "retest"):
        lines = (HERE/(name+".jsonl")).read_text(encoding="utf8").splitlines()
        records = [json.loads(line) for line in lines]
        expected = [key for key, row in gold.items() if name=="baseline" or row["fault"]]
        if [r["id"] for r in records] != expected:
            raise ValueError("Missing or duplicate rows")
        for r in records:
            for k, v in score(gold[r["id"]], r).items():
                if r[k] != v:
                    raise ValueError((r["id"], k))
        print(name, summarize(records))
        if name == "baseline":
            print("matched baseline", summarize([r for r in records if r["fault"]]))
    for name in ("offline_before", "offline_after", "extra_results"):
        data = json.loads((HERE/(name+".json")).read_text(encoding="utf8"))
        for version in (("old", "new") if isinstance(data, list) else ("actual",)):
            rows = data if isinstance(data, list) else data["ranks"]
            print(name, version, len(rows), [sum(r["expected"] in r[version][:k] for r in rows)
                                            for k in (1, 3)])


if __name__ == "__main__":
    review()
