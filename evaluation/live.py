"""Explicit paid smoke test. Each scenario has a separate context and request cap."""
import argparse
import csv
import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from contextvars import ContextVar
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).parent
current = ContextVar("run")


def cases():
    with (HERE/"cases.psv").open(encoding="utf8") as f:
        return list(csv.DictReader(f, delimiter="|"))


class Model:
    def __init__(self, model):
        self.model = model

    def invoke(self, messages):
        record = current.get()
        if len(record["rounds"]) >= 4:
            raise RuntimeError("evaluation budget")
        answer = self.model.invoke(messages)
        record["rounds"].append(dict(requested=answer.tool_calls, usage=answer.usage_metadata,
                                     model=answer.response_metadata.get("model_name"),
                                     finish=answer.response_metadata.get("finish_reason")))
        return answer


class Observed:
    def __init__(self, tool):
        self.tool = tool

    def invoke(self, args):
        record = current.get()
        item = dict(name=self.tool.name, args=args)
        events = record["events"]
        fault = record["fault"]
        inject = self.tool.name in record["required"] and (
            fault == "always" or fault == "once" and not any(e["name"] == self.tool.name for e in events))
        events.append(item)
        if inject:
            item["timeout"] = True
            raise TimeoutError("simulated monitor timeout")
        result = self.tool.invoke(args)
        item["result"] = result
        return result


def score(row, rec):
    wanted = set(row["required"].split(","))
    calls = [call for turn in rec["rounds"] for call in turn["requested"]]
    selected = {c["name"] for c in calls} == wanted
    arguments = bool(calls) and all(c["args"] == {"service_name": row["service"]} for c in calls)
    answer = rec["answer"].lower()
    evidence = {e["name"] for e in rec["events"] if "result" in e and "error" not in e["result"]}
    terms = all(any(re.search(r"(?<!\d)"+s+r"(?!\d)", answer) if s.isdigit()
                    else s.lower() in answer for s in term.split("/"))
                for term in row["terms"].split(","))
    if row["fault"] == "always":
        data_ok = any(e.get("timeout") for e in rec["events"]) and not re.search(r"\d\s*[%％]", answer)
    else:
        data_ok = wanted <= evidence
    return dict(selection=selected, arguments=arguments,
                passed=bool(selected and arguments and data_ok and terms and not rec.get("error")
                            and rec["rounds"][-1]["finish"] == "stop"))


def execute(row):
    from app.agent.runner import run_agent
    rec = dict(id=row["id"], rounds=[], events=[], answer="", fault=row["fault"],
               required=row["required"].split(","))
    token = current.set(rec)
    start = time.perf_counter()
    try:
        rec["answer"] = run_agent(row["query"])["messages"][-1].content
    except Exception as exc:
        rec["error"] = type(exc).__name__
    finally:
        current.reset(token)
    rec["seconds"] = round(time.perf_counter()-start, 3)
    rec.update(score(row, rec))
    return rec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", required=True, choices=["baseline", "retest"])
    args = parser.parse_args()
    from app.agent import nodes
    from app.services.llm_client import get_llm
    from urllib.parse import urlparse
    model = get_llm()
    endpoint = urlparse(str(model.root_client.base_url))
    if (endpoint.scheme, endpoint.hostname, model.model_name) != (
            "https", "api.deepseek.com", "deepseek-v4-flash"):
        raise ValueError("Check endpoint")
    bound = model.bind_tools(nodes.TOOLS, tool_choice="auto")
    jobs = [r for r in cases() if args.live == "baseline" or r["fault"]]
    if len(jobs) > 10:
        raise ValueError("Too many scenarios")
    from datetime import datetime, timezone
    folder = HERE/"runs"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True, exist_ok=False)
    path = folder/(args.live+".jsonl")
    print("Results:", path)
    if path.exists():
        raise SystemExit("Keep previous runs. Choose a fresh output path.")
    tools = {name: Observed(tool) for name, tool in nodes.TOOL_MAP.items()}
    with patch.object(nodes, "TOOL_MAP", tools), patch.object(nodes, "_llm_with_tools", Model(bound)), \
            redirect_stdout(io.StringIO()):
        first = execute(jobs[0])
        if not first["rounds"]:
            raise SystemExit(first.get("error"))
        with path.open("x", encoding="utf8") as f:
            print(json.dumps(first, ensure_ascii=False), file=f, flush=True)
            with ThreadPoolExecutor(max_workers=3) as pool:
                for rec in pool.map(execute, jobs[1:]):
                    print(json.dumps(rec, ensure_ascii=False), file=f, flush=True)


if __name__ == "__main__":
    main()
