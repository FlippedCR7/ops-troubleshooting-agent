"""API 请求和响应模型。"""

from typing import Literal

from pydantic import BaseModel, field_validator


class HealthResponse(BaseModel):
    status: Literal["ok"]


class DiagnoseRequest(BaseModel):
    query: str

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        """去除首尾空白并拒绝空查询。"""
        stripped_value = value.strip()
        if not stripped_value:
            raise ValueError("query must not be empty")
        return stripped_value


class DiagnoseResponse(BaseModel):
    status: Literal["success"]
    query: str
    answer: str
    tool_calls: list[str]
