"""Reproducible failure injection. No network calls."""
import io
import json
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage
from app.agent import nodes, runner


def simulate(kind):
    model = Mock()
    tool = Mock()
    tool.invoke.return_value = {"cpu_usage": 35}
    if kind == "timeout":
        tool.invoke.side_effect = TimeoutError("simulated")
    name = "invalid" if kind == "unknown" else "get_cpu_usage"

    def repeat(messages):
        service = str(len(messages)) if kind == "timeout" else "order-service"
        return AIMessage(content="", tool_calls=[dict(
            name=name, args={"service_name":service}, id=str(len(messages)))])

    model.invoke.side_effect = repeat
    with patch.object(nodes,"_llm_with_tools", model), \
            patch.object(nodes,"TOOL_MAP", {"get_cpu_usage":tool}), redirect_stdout(io.StringIO()):
        try:
            final = runner.run_agent("simulation")["messages"][-1]
            status = final.content
        except Exception as exc:
            status = type(exc).__name__
    return dict(kind=kind, status=status, rounds=model.invoke.call_count, attempts=tool.invoke.call_count)


if __name__ == "__main__":
    print(json.dumps([simulate(k) for k in ("duplicate","unknown","timeout")],ensure_ascii=False,indent=2))
