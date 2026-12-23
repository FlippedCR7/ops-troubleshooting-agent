"""Re-run archived model actions against current local tools. No new model inference."""
import io
import json
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage, ToolMessage

from app.agent import nodes, runner
from evaluation.live import HERE, Observed, cases, current


def replay(row, saved):
    steps = [AIMessage(content="" if turn["requested"] else saved["answer"],
                       tool_calls=turn["requested"]) for turn in saved["rounds"]]
    model = Mock()
    model.invoke.side_effect = steps
    tools = {key:Observed(value) for key,value in nodes.TOOL_MAP.items()}
    rec = {"events":[], "required":row["required"].split(","), "fault":row["fault"]}
    token = current.set(rec)
    try:
        with patch.object(nodes,"_llm_with_tools",model), patch.object(nodes,"TOOL_MAP",tools), \
                redirect_stdout(io.StringIO()):
            state = runner.run_agent(row["query"])
    finally:
        current.reset(token)
    responses = [m.tool_call_id for m in state["messages"] if isinstance(m, ToolMessage)]
    requests = [c["id"] for step in steps for c in step.tool_calls]
    return dict(id=row["id"], calls=len(requests), attempts=len(rec["events"]),
                events_match=rec["events"] == saved["events"],
                ids_match=requests == responses, finished=model.invoke.call_count == len(steps)
                and state["messages"][-1].content == saved["answer"])


def check():
    gold = {r["id"]:r for r in cases()}
    output = []
    for name in ("baseline","retest"):
        for line in (HERE/(name+".jsonl")).read_text(encoding="utf8").splitlines():
            record = json.loads(line)
            row = gold[record["id"]]
            if bool(row["fault"]) == (name == "retest"):
                output.append(replay(row,record))
    return output


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
