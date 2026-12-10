"""Streamlit chat interface for the Our Future Health Documentation Assistant."""

from __future__ import annotations

import asyncio
import os
import uuid
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from ofh_app.config import (
    AVAILABLE_MODELS,
    DEFAULT_MODEL,
    GITBOOK_DOCS_BASE_URL,
    GITBOOK_MCP_URL,
)
from ofh_app.graph import AgentResponse, run_agent_turn
from ofh_app.observability import LangfuseTracker, load_langfuse_config

load_dotenv()

st.set_page_config(
    page_title="Our Future Health Docs Assistant",
    page_icon="🧬",
    layout="wide",
)

STARTER_QUESTIONS = [
    "What data types are available in the Our Future Health TRE?",
    "How does the POCT Lipid Profile validation study work?",
    "What changed between questionnaire versions v2.2 and v2.3?",
    "How are clinic measurements collected during an in-person appointment?",
]


def _get_secrets_dict() -> dict[str, Any]:
    """Safely read Streamlit secrets without crashing if no secrets.toml exists."""
    try:
        return dict(st.secrets)
    except Exception:
        return {}


@st.cache_resource
def _get_tracker(public_key: str, secret_key: str, host: str) -> LangfuseTracker:
    from ofh_app.observability import LangfuseConfig

    return LangfuseTracker(
        LangfuseConfig(public_key=public_key, secret_key=secret_key, host=host)
    )


def _init_session_state() -> None:
    if "session_id" not in st.session_state:
        st.session_state.session_id = f"ofh-{uuid.uuid4().hex[:12]}"
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "feedback_sent" not in st.session_state:
        st.session_state.feedback_sent = {}


def _render_diagnostics(msg: dict[str, Any]) -> None:
    guardrails = msg.get("guardrails")
    tool_calls = msg.get("tool_calls", [])
    if not guardrails and not tool_calls:
        return

    with st.expander("Guardrails & MCP Tool Calls", expanded=False):
        if guardrails:
            c1, c2, c3 = st.columns(3)
            pii_label = (
                f"Redacted ({', '.join(guardrails['pii_types'])})"
                if guardrails["pii_detected"]
                else "Clean"
            )
            c1.metric("PII Check", pii_label)
            c2.metric(
                "Input Guardrail",
                "Passed" if guardrails["input_passed"] else "Blocked",
            )
            c3.metric(
                "Output Grounding",
                "Grounded" if guardrails["output_grounded"] else "Revised",
            )
            if guardrails.get("input_reason"):
                st.caption(f"**Input check:** {guardrails['input_reason']}")
            if guardrails.get("output_reason"):
                st.caption(f"**Output check:** {guardrails['output_reason']}")

        if tool_calls:
            st.markdown("**GitBook MCP Tool Calls:**")
            for idx, tc in enumerate(tool_calls, start=1):
                st.code(f"{idx}. {tc['name']}({tc['args']})", language="text")
        else:
            st.caption("No MCP tool calls were required for this response.")


def _render_feedback(msg: dict[str, Any], index: int, tracker: LangfuseTracker) -> None:
    trace_id = msg.get("trace_id") or ""
    if not tracker.enabled or not trace_id:
        return

    key = f"feedback_{index}_{trace_id}"
    selected = st.feedback("thumbs", key=key)
    if selected is not None and st.session_state.feedback_sent.get(key) != selected:
        tracker.log_score(
            trace_id=trace_id,
            name="user_feedback",
            value=int(selected),
            comment="Streamlit thumbs feedback",
        )
        st.session_state.feedback_sent[key] = selected
        st.toast("Feedback logged to Langfuse.", icon="✅")


def _get_openrouter_api_key(secrets: dict[str, Any]) -> str:
    """Read OPENROUTER_API_KEY from environment (.env / Render env vars) or Streamlit secrets."""
    return str(os.getenv("OPENROUTER_API_KEY") or secrets.get("OPENROUTER_API_KEY") or "").strip()


def main() -> None:
    _init_session_state()
    secrets = _get_secrets_dict()
    openrouter_api_key = _get_openrouter_api_key(secrets)
    lf_cfg = load_langfuse_config(secrets)
    tracker = _get_tracker(lf_cfg.public_key, lf_cfg.secret_key, lf_cfg.host)

    with st.sidebar:
        st.header("Configuration")
        selected_model = st.selectbox(
            "OpenRouter Model",
            options=[*AVAILABLE_MODELS, "Custom..."],
            index=AVAILABLE_MODELS.index(DEFAULT_MODEL),
        )
        if selected_model == "Custom...":
            model_name = st.text_input(
                "Custom OpenRouter Model ID",
                value=DEFAULT_MODEL,
                placeholder="provider/model-name",
            ).strip() or DEFAULT_MODEL
        else:
            model_name = selected_model

        st.divider()
        st.subheader("System Status")
        st.markdown(f"- **MCP Server:** [GitBook Live MCP]({GITBOOK_MCP_URL})")
        st.markdown(f"- **Docs Source:** [Our Future Health]({GITBOOK_DOCS_BASE_URL})")
        if openrouter_api_key:
            st.success("OpenRouter API key loaded from environment")
        else:
            st.error("Missing `OPENROUTER_API_KEY` in `.env` / Render environment variables.")
        if tracker.enabled:
            st.success(f"Langfuse tracing active ({lf_cfg.host})")
        else:
            st.info(
                "Langfuse tracing disabled. Set `LANGFUSE_PUBLIC_KEY` and "
                "`LANGFUSE_SECRET_KEY` in `.env` or Render env vars to enable."
            )

        st.markdown(
            "**Active Guardrails:**\n"
            "- Deterministic PII redaction (NHS/NI/email/phone/card)\n"
            "- Topic scope & prompt-injection defense\n"
            "- No personal medical/clinical advice\n"
            "- Output grounding & citation verifier"
        )

        st.divider()
        if st.button("Clear conversation", use_container_width=True):
            st.session_state.messages = []
            st.session_state.session_id = f"ofh-{uuid.uuid4().hex[:12]}"
            st.rerun()

    st.title("🧬 Our Future Health Documentation Assistant")
    st.caption(
        "Powered by GitBook's hosted MCP server, LangGraph, OpenRouter, Langfuse tracing, "
        "and layered input/output guardrails. For research documentation only — not medical advice."
    )

    if not openrouter_api_key:
        st.error(
            "Server is missing `OPENROUTER_API_KEY`. Add it to your `.env` file locally "
            "or to Environment Variables in your Render service settings."
        )

    # Starter prompt buttons when chat is empty
    if not st.session_state.messages:
        st.markdown("**Try an example question:**")
        cols = st.columns(2)
        for idx, question in enumerate(STARTER_QUESTIONS):
            if cols[idx % 2].button(question, use_container_width=True):
                st.session_state.pending_prompt = question
                st.rerun()

    # Render conversation history
    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            if msg.get("pii_warning"):
                st.warning(msg["pii_warning"])
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_diagnostics(msg)
                _render_feedback(msg, idx, tracker)

    prompt = st.chat_input(
        "Ask about Our Future Health datasets, TRE, questionnaires, biomarkers...",
        disabled=not bool(openrouter_api_key),
    )
    if not prompt and st.session_state.pending_prompt:
        if openrouter_api_key:
            prompt = st.session_state.pending_prompt
            st.session_state.pending_prompt = None
        else:
            st.session_state.pending_prompt = None

    if prompt:
        if not openrouter_api_key:
            st.error("Missing `OPENROUTER_API_KEY` in environment.")
            st.stop()

        history_before = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages
        ]
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Checking guardrails & querying Our Future Health MCP..."):
                try:
                    response: AgentResponse = asyncio.run(
                        run_agent_turn(
                            user_query=prompt,
                            chat_history=history_before,
                            openrouter_api_key=openrouter_api_key,
                            model_name=model_name,
                            tracker=tracker,
                            session_id=st.session_state.session_id,
                        )
                    )
                except Exception as exc:
                    st.error(
                        f"Request failed: {exc}\n\n"
                        "Verify your OpenRouter API key, model ID, and network access to the GitBook MCP server."
                    )
                    st.stop()

            pii_warning = ""
            if response.guardrails.pii_detected:
                pii_warning = (
                    "Sensitive PII was detected and automatically redacted before processing: "
                    f"`{', '.join(response.guardrails.pii_types)}`."
                )
                st.warning(pii_warning)

            st.markdown(response.answer)

            assistant_record = {
                "role": "assistant",
                "content": response.answer,
                "pii_warning": pii_warning,
                "guardrails": {
                    "pii_detected": response.guardrails.pii_detected,
                    "pii_types": response.guardrails.pii_types,
                    "input_passed": response.guardrails.input_passed,
                    "input_reason": response.guardrails.input_reason,
                    "output_grounded": response.guardrails.output_grounded,
                    "output_has_citations": response.guardrails.output_has_citations,
                    "output_reason": response.guardrails.output_reason,
                },
                "tool_calls": [
                    {"name": tc.name, "args": tc.args} for tc in response.tool_calls
                ],
                "trace_id": response.trace_id,
            }
            st.session_state.messages.append(assistant_record)
            _render_diagnostics(assistant_record)
            _render_feedback(
                assistant_record,
                len(st.session_state.messages) - 1,
                tracker,
            )


if __name__ == "__main__":
    main()
