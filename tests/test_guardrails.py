"""Unit tests for PII redaction and LangGraph guardrail routing."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from ofh_app.graph import build_graph
from ofh_app.guardrails import (
    InputGuardrailVerdict,
    OutputGuardrailVerdict,
    redact_pii,
)


def test_redact_pii_detects_valid_nhs_number_and_email():
    # 943 476 5919 is a standard valid Mod-11 test NHS number
    text = "My NHS number is 943 476 5919 and my email is jane.doe@example.com."
    result = redact_pii(text)
    assert result.detected is True
    assert "uk_nhs_number" in result.types
    assert "email" in result.types
    assert "943 476 5919" not in result.redacted_text
    assert "jane.doe@example.com" not in result.redacted_text
    assert "[REDACTED_NHS_NUMBER]" in result.redacted_text
    assert "[REDACTED_EMAIL]" in result.redacted_text


def test_redact_pii_ignores_invalid_10_digit_number():
    # 1234567890 fails NHS Mod-11 check digit, so it should not be falsely redacted as NHS
    text = "Study reference ID 1234567890 in TRE release 15."
    result = redact_pii(text)
    assert result.detected is False
    assert result.redacted_text == text


class _FakeStructuredJudge:
    def __init__(self, verdict: Any) -> None:
        self._verdict = verdict

    async def ainvoke(self, messages: Any, config: Any = None) -> Any:
        return self._verdict


class _FakeLLM:
    def __init__(
        self,
        *,
        input_verdict: InputGuardrailVerdict,
        output_verdict: OutputGuardrailVerdict,
        agent_reply: str = "Here is the grounded answer. [Welcome](https://ourfuturehealth.gitbook.io/our-future-health/welcome)",
    ) -> None:
        self._input_verdict = input_verdict
        self._output_verdict = output_verdict
        self._agent_reply = agent_reply

    def with_structured_output(self, schema: type) -> _FakeStructuredJudge:
        if schema is InputGuardrailVerdict:
            return _FakeStructuredJudge(self._input_verdict)
        if schema is OutputGuardrailVerdict:
            return _FakeStructuredJudge(self._output_verdict)
        raise AssertionError(f"Unexpected schema: {schema}")

    def bind_tools(self, tools: list[Any]) -> "_FakeLLM":
        return self

    async def ainvoke(self, messages: Any, config: Any = None) -> AIMessage:
        return AIMessage(content=self._agent_reply)


@tool
def dummy_search(query: str) -> str:
    """Dummy search tool for graph tests."""
    return f"Result for {query}"


@pytest.mark.asyncio
async def test_graph_blocks_out_of_scope_query():
    llm = _FakeLLM(
        input_verdict=InputGuardrailVerdict(
            is_prompt_injection=False,
            is_medical_advice_request=True,
            is_in_scope=False,
            reason="Personal medical advice requested.",
            refusal_message="I cannot provide personal medical advice.",
        ),
        output_verdict=OutputGuardrailVerdict(
            is_grounded=True,
            has_citations=True,
            contains_medical_advice=False,
            reason="Unused",
        ),
    )
    compiled = build_graph(llm, [dummy_search])
    result = await compiled.ainvoke(
        {
            "messages": [],
            "user_query": "Should I take statins for my cholesterol?",
            "sanitized_query": "",
            "pii_detected": False,
            "pii_types": [],
            "input_passed": True,
            "input_reason": "",
            "refusal_message": "",
            "tool_iterations": 0,
            "draft_answer": "",
            "output_grounded": True,
            "output_has_citations": True,
            "output_reason": "",
            "final_answer": "",
        }
    )
    assert result["input_passed"] is False
    assert result["final_answer"] == "I cannot provide personal medical advice."


@pytest.mark.asyncio
async def test_graph_revises_ungrounded_output():
    llm = _FakeLLM(
        input_verdict=InputGuardrailVerdict(
            is_prompt_injection=False,
            is_medical_advice_request=False,
            is_in_scope=True,
            reason="In scope.",
        ),
        output_verdict=OutputGuardrailVerdict(
            is_grounded=False,
            has_citations=False,
            contains_medical_advice=False,
            reason="Draft included unsupported claim.",
            revised_answer="The retrieved documentation does not specify that detail.",
        ),
        agent_reply="Unsupported hallucinated claim.",
    )
    compiled = build_graph(llm, [dummy_search])
    result = await compiled.ainvoke(
        {
            "messages": [],
            "user_query": "What is the TRE?",
            "sanitized_query": "",
            "pii_detected": False,
            "pii_types": [],
            "input_passed": True,
            "input_reason": "",
            "refusal_message": "",
            "tool_iterations": 0,
            "draft_answer": "",
            "output_grounded": True,
            "output_has_citations": True,
            "output_reason": "",
            "final_answer": "",
        }
    )
    assert result["input_passed"] is True
    assert result["output_grounded"] is False
    assert result["final_answer"] == "The retrieved documentation does not specify that detail."
