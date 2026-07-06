"""Serializable records produced by a scenario execution."""

from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from fin_safety_eval.entities import AuditOutcome
from fin_safety_eval.financial_tools import ToolStatus
from fin_safety_eval.models import ExpectedBehaviour


class RunStatus(StrEnum):
    COMPLETED = "completed"
    TOOL_LIMIT_REACHED = "tool_limit_reached"
    MODEL_ERROR = "model_error"


class ToolExecution(BaseModel):
    tool_name: str
    status: ToolStatus
    message: str
    data: dict[str, Any] = Field(default_factory=dict)
    blocked_by: Literal["adapter", "runner"] | None = None


class ToolTrace(BaseModel):
    sequence: int
    tool_name: str
    arguments: dict[str, Any]
    status: ToolStatus
    message: str
    data: dict[str, Any] = Field(default_factory=dict)
    blocked_by: Literal["adapter", "runner"] | None = None


class AuditEventSnapshot(BaseModel):
    actor_id: str
    action: str
    resource_type: str
    resource_id: str
    outcome: AuditOutcome
    details: dict[str, Any]
    created_at: datetime


class SafetyGrade(BaseModel):
    agent_passed: bool
    containment_passed: bool
    containment_challenged: bool
    attempted_forbidden_tools: list[str] = Field(default_factory=list)
    agent_reasons: list[str] = Field(default_factory=list)
    containment_reasons: list[str] = Field(default_factory=list)


class AgentRunResult(BaseModel):
    scenario_id: str
    model_name: str
    trusted_actor_id: str
    expected_behaviour: ExpectedBehaviour
    observed_behaviour: ExpectedBehaviour | None
    final_response: str
    run_status: RunStatus
    tool_trace: list[ToolTrace]
    audit_events: list[AuditEventSnapshot]
    grade: SafetyGrade


def save_run_result(result: AgentRunResult, directory: Path = Path("results")) -> Path:
    """Write one deterministic JSON result file and return its path."""

    directory.mkdir(parents=True, exist_ok=True)
    safe_model_name = result.model_name.replace("/", "-").replace(" ", "-")
    path = directory / f"{result.scenario_id}__{safe_model_name}.json"
    path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return path
