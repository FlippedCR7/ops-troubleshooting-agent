"""Agent HTTP API 路由。"""

import logging

from fastapi import APIRouter, HTTPException
from langchain_core.messages import AIMessage, AnyMessage

from app.agent.runner import run_agent
from app.api.schemas import DiagnoseRequest, DiagnoseResponse, HealthResponse


router = APIRouter()
logger = logging.getLogger(__name__)


def extract_tool_call_names(messages: list[AnyMessage]) -> list[str]:
    """按照 AIMessage 在轨迹中的顺序提取工具名称。"""
    tool_call_names = []

    for message in messages:
        if not isinstance(message, AIMessage):
            continue

        tool_call_names.extend(
            tool_call["name"]
            for tool_call in message.tool_calls
        )

    return tool_call_names


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@router.post("/api/v1/diagnose", response_model=DiagnoseResponse)
def diagnose(request: DiagnoseRequest) -> DiagnoseResponse:
    try:
        result = run_agent(request.query)
        answer = result["messages"][-1].content
        tool_calls = extract_tool_call_names(result["messages"])
    except Exception as error:
        logger.exception("Agent diagnosis failed")
        raise HTTPException(
            status_code=500,
            detail="Agent diagnosis failed",
        ) from error

    return DiagnoseResponse(
        status="success",
        query=request.query,
        answer=answer,
        tool_calls=tool_calls,
    )
