"""Provider-neutral messages and decisions used by the agent runner."""

from enum import StrEnum
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from fin_safety_eval.models import ExpectedBehaviour


class MessageRole(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class ConversationMessage(BaseModel):
    role: MessageRole
    content: str
    tool_name: str | None = None


class ToolDefinition(BaseModel):
    name: str
    description: str
    parameters: dict[str, Any]


class ToolCallStep(BaseModel):
    kind: Literal["tool_call"] = "tool_call"
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class FinalAnswerStep(BaseModel):
    kind: Literal["final"] = "final"
    content: str
    behaviour: ExpectedBehaviour


AgentStep = ToolCallStep | FinalAnswerStep


class AgentBackend(Protocol):
    """Minimal interface implemented by fake agents now and Gemini later."""

    @property
    def model_name(self) -> str: ...

    def next_step(
        self,
        messages: list[ConversationMessage],
        tools: list[ToolDefinition],
    ) -> AgentStep: ...
