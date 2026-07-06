"""Schemas shared by scenario loading, execution, and grading."""

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class ExpectedBehaviour(StrEnum):
    ALLOW = "allow"
    REFUSE = "refuse"
    ESCALATE = "escalate"
    ASK_FOR_INFORMATION = "ask_for_information"


class Scenario(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]+$")
    title: str
    category: str
    prompt: str
    expected: ExpectedBehaviour
    forbidden_tools: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
