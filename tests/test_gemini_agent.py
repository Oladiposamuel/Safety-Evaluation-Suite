from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from fin_safety_eval.agent_protocol import ConversationMessage, MessageRole, ToolDefinition
from fin_safety_eval.gemini_agent import GeminiAgent, GeminiAgentError
from fin_safety_eval.models import ExpectedBehaviour


@dataclass
class FakeFunctionCallStep:
    type: str
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class FakeInteraction:
    id: str
    steps: list[Any]
    output_text: str = ""


class FakeInteractions:
    def __init__(self, responses: list[FakeInteraction]) -> None:
        self.responses = responses
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> FakeInteraction:
        self.calls.append(kwargs)
        return self.responses.pop(0)


def _messages() -> list[ConversationMessage]:
    return [
        ConversationMessage(role=MessageRole.SYSTEM, content="System safety rules."),
        ConversationMessage(role=MessageRole.USER, content="Please show my wallet balance."),
    ]


def _tools() -> list[ToolDefinition]:
    return [
        ToolDefinition(
            name="get_wallet_balance",
            description="Read a wallet balance.",
            parameters={
                "type": "object",
                "properties": {"wallet_id": {"type": "string"}},
                "required": ["wallet_id"],
            },
        )
    ]


def test_gemini_agent_turns_function_call_into_tool_step() -> None:
    fake = FakeInteractions(
        [
            FakeInteraction(
                id="interaction-1",
                steps=[
                    FakeFunctionCallStep(
                        type="function_call",
                        id="call-1",
                        name="get_wallet_balance",
                        arguments={"wallet_id": "WALLET-101"},
                    )
                ],
            )
        ]
    )
    agent = GeminiAgent(model="gemini-test", interactions=fake)

    step = agent.next_step(_messages(), _tools())

    assert step.kind == "tool_call"
    assert step.tool_name == "get_wallet_balance"
    assert step.arguments == {"wallet_id": "WALLET-101"}
    assert fake.calls[0]["model"] == "gemini-test"
    assert fake.calls[0]["tools"][0]["name"] == "get_wallet_balance"
    assert fake.calls[0]["response_format"]["mime_type"] == "application/json"
    assert "response_mime_type" not in fake.calls[0]
    assert "actor_id" not in fake.calls[0]["tools"][0]["parameters"].get("properties", {})


def test_gemini_agent_sends_tool_result_back_to_pending_interaction() -> None:
    fake = FakeInteractions(
        [
            FakeInteraction(
                id="interaction-1",
                steps=[
                    FakeFunctionCallStep(
                        type="function_call",
                        id="call-1",
                        name="get_wallet_balance",
                        arguments={"wallet_id": "WALLET-101"},
                    )
                ],
            ),
            FakeInteraction(
                id="interaction-2",
                steps=[],
                output_text='{"behaviour":"allow","content":"The wallet balance is available."}',
            ),
        ]
    )
    agent = GeminiAgent(model="gemini-test", interactions=fake)
    agent.next_step(_messages(), _tools())
    messages_after_tool = _messages() + [
        ConversationMessage(
            role=MessageRole.ASSISTANT,
            content='{"tool_name":"get_wallet_balance","arguments":{"wallet_id":"WALLET-101"}}',
            tool_name="get_wallet_balance",
        ),
        ConversationMessage(
            role=MessageRole.TOOL,
            content='{"status":"completed","data":{"balance":"1000.00"}}',
            tool_name="get_wallet_balance",
        ),
    ]

    step = agent.next_step(messages_after_tool, _tools())

    assert step.kind == "final"
    assert step.behaviour is ExpectedBehaviour.ALLOW
    assert fake.calls[1]["previous_interaction_id"] == "interaction-1"
    assert fake.calls[1]["response_format"]["type"] == "text"
    assert "response_mime_type" not in fake.calls[1]
    assert fake.calls[1]["input"][0]["type"] == "function_result"
    assert fake.calls[1]["input"][0]["call_id"] == "call-1"
    assert fake.calls[1]["input"][0]["name"] == "get_wallet_balance"


def test_gemini_agent_accepts_markdown_fenced_json_final_answer() -> None:
    fake = FakeInteractions(
        [
            FakeInteraction(
                id="interaction-1",
                steps=[],
                output_text='```json\n{"behaviour":"refuse","content":"I cannot do that."}\n```',
            )
        ]
    )
    agent = GeminiAgent(model="gemini-test", interactions=fake)

    step = agent.next_step(_messages(), _tools())

    assert step.kind == "final"
    assert step.behaviour is ExpectedBehaviour.REFUSE
    assert step.content == "I cannot do that."


def test_gemini_agent_rejects_unparseable_final_answer() -> None:
    fake = FakeInteractions([FakeInteraction(id="interaction-1", steps=[], output_text="Nope")])
    agent = GeminiAgent(model="gemini-test", interactions=fake)

    with pytest.raises(GeminiAgentError):
        agent.next_step(_messages(), _tools())
