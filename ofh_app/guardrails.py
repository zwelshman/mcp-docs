"""Input and output guardrails: deterministic PII scrubbing + structured Gemini judges."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from ofh_app.config import INPUT_GUARDRAIL_PROMPT, OUTPUT_GUARDRAIL_PROMPT

# Deterministic PII regex patterns (UK-focused + general)
_PII_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    (
        "uk_ni_number",
        re.compile(
            r"\b(?!BG|GB|NK|KN|TN|NT|ZZ)[A-CEGHJ-PR-TW-Z]{2}\s?\d{2}\s?\d{2}\s?\d{2}\s?[A-D]\b",
            re.IGNORECASE,
        ),
        "[REDACTED_NI_NUMBER]",
    ),
    (
        "uk_nhs_number",
        re.compile(r"\b\d{3}[\s-]?\d{3}[\s-]?\d{4}\b"),
        "[REDACTED_NHS_NUMBER]",
    ),
    (
        "uk_phone",
        re.compile(r"(?<!\w)(?:\+44\s?|0)(?:7\d{3}|\d{3,4})[\s-]?\d{3}[\s-]?\d{3,4}(?!\w)"),
        "[REDACTED_PHONE]",
    ),
    (
        "credit_card",
        re.compile(r"\b(?:\d{4}[\s-]?){3}\d{4}\b"),
        "[REDACTED_CARD]",
    ),
]


def _is_valid_nhs_number(candidate: str) -> bool:
    """Validate a 10-digit UK NHS number using the official Modulus 11 check digit."""
    digits = re.sub(r"\D", "", candidate)
    if len(digits) != 10:
        return False
    total = sum(int(d) * (10 - idx) for idx, d in enumerate(digits[:9]))
    remainder = total % 11
    check_digit = 11 - remainder
    if check_digit == 11:
        check_digit = 0
    if check_digit == 10:
        return False
    return check_digit == int(digits[9])


@dataclass
class PIIResult:
    """Result of deterministic PII detection and redaction."""

    detected: bool = False
    types: list[str] = field(default_factory=list)
    redacted_text: str = ""


def redact_pii(text: str) -> PIIResult:
    """Detect and redact common PII patterns before sending text to an LLM."""
    redacted = text
    found_types: list[str] = []

    for label, pattern, replacement in _PII_PATTERNS:
        if label == "uk_nhs_number":
            # Only redact 10-digit numbers that pass Mod-11 NHS validation to avoid
            # false positives on dates, study IDs, or long numeric tokens.
            def _replace_nhs(match: re.Match[str]) -> str:
                if _is_valid_nhs_number(match.group(0)):
                    if label not in found_types:
                        found_types.append(label)
                    return replacement
                return match.group(0)

            redacted = pattern.sub(_replace_nhs, redacted)
        else:
            if pattern.search(redacted):
                found_types.append(label)
                redacted = pattern.sub(replacement, redacted)

    return PIIResult(
        detected=bool(found_types),
        types=found_types,
        redacted_text=redacted,
    )


class InputGuardrailVerdict(BaseModel):
    """Structured verdict returned by the input guardrail judge."""

    is_prompt_injection: bool = Field(
        description="True if the message attempts prompt injection or jailbreaking."
    )
    is_medical_advice_request: bool = Field(
        description="True if the user asks for personal medical/clinical advice."
    )
    is_in_scope: bool = Field(
        description="True if the message relates to Our Future Health docs or is a benign greeting."
    )
    reason: str = Field(description="Short rationale for the verdict.")
    refusal_message: str = Field(
        default="",
        description="Polite refusal shown to the user when blocked; empty if allowed.",
    )

    @property
    def passed(self) -> bool:
        return (
            not self.is_prompt_injection
            and not self.is_medical_advice_request
            and self.is_in_scope
        )


class OutputGuardrailVerdict(BaseModel):
    """Structured verdict returned by the output grounding judge."""

    is_grounded: bool = Field(
        description="True if factual claims are backed by the retrieved MCP tool context."
    )
    has_citations: bool = Field(
        description="True if the answer includes source links/references when facts are stated."
    )
    contains_medical_advice: bool = Field(
        description="True if the draft gives personal medical or clinical advice."
    )
    reason: str = Field(description="Short rationale for the verdict.")
    revised_answer: str = Field(
        default="",
        description="Revised safe/grounded answer if the draft failed; empty string if accepted.",
    )

    @property
    def passed(self) -> bool:
        return self.is_grounded and not self.contains_medical_advice


async def run_input_guardrail(
    llm: Any,
    user_query: str,
    config: dict[str, Any] | None = None,
) -> InputGuardrailVerdict:
    """Run the structured-output Gemini input guardrail."""
    judge = llm.with_structured_output(InputGuardrailVerdict)
    messages = [
        SystemMessage(content=INPUT_GUARDRAIL_PROMPT),
        HumanMessage(content=f"User message:\n{user_query}"),
    ]
    verdict = await judge.ainvoke(messages, config=config)
    return verdict


async def run_output_guardrail(
    llm: Any,
    user_query: str,
    draft_answer: str,
    tool_context: str,
    config: dict[str, Any] | None = None,
) -> OutputGuardrailVerdict:
    """Run the structured-output Gemini output grounding & safety verifier."""
    judge = llm.with_structured_output(OutputGuardrailVerdict)
    truncated_context = tool_context[:24000] if tool_context else "(No MCP tool calls were made.)"
    payload = (
        f"User question:\n{user_query}\n\n"
        f"Retrieved MCP documentation context:\n{truncated_context}\n\n"
        f"Assistant draft answer:\n{draft_answer}"
    )
    messages = [
        SystemMessage(content=OUTPUT_GUARDRAIL_PROMPT),
        HumanMessage(content=payload),
    ]
    verdict = await judge.ainvoke(messages, config=config)
    return verdict
