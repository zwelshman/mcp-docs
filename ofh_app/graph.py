"""LangGraph StateGraph wiring PII redaction, input/output guardrails, and GitBook MCP tools."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from ofh_app.config import (
    AGENT_SYSTEM_PROMPT,
    ALLOWED_MCP_TOOLS,
    DEFAULT_MODEL,
    GITBOOK_MCP_URL,
    MAX_TOOL_ITERATIONS,
    OPENROUTER_BASE_URL,
)
from ofh_app.guardrails import (
    InputGuardrailVerdict,
    OutputGuardrailVerdict,
    PIIResult,
    redact_pii,
    run_input_guardrail,
    run_output_guardrail,
)
from ofh_app.observability import LangfuseTracker


class AgentState(TypedDict):
    """State passed between LangGraph nodes."""

    messages: Annotated[list[BaseMessage], add_messages]
    user_query: str
    sanitized_query: str
    pii_detected: bool
    pii_types: list[str]
    input_passed: bool
    input_reason: str
    refusal_message: str
    tool_iterations: int
    draft_answer: str
    output_grounded: bool
    output_has_citations: bool
    output_reason: str
    final_answer: str


@dataclass
class GuardrailReport:
    """Structured summary of guardrail outcomes for UI display and Langfuse scoring."""

    pii_detected: bool = False
    pii_types: list[str] = field(default_factory=list)
    input_passed: bool = True
    input_reason: str = ""
    output_grounded: bool = True
    output_has_citations: bool = True
    output_reason: str = ""


@dataclass
class ToolCallSummary:
    """Summary of an MCP tool call executed during a turn."""

    name: str
    args: dict[str, Any]


@dataclass
class AgentResponse:
    """Full response returned to the Streamlit UI."""

    answer: str
    guardrails: GuardrailReport
    tool_calls: list[ToolCallSummary] = field(default_factory=list)
    trace_id: str = ""


def _extract_text(content: Any) -> str:
    """Normalize LangChain message content (str or multimodal list) into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(parts)
    return str(content)


def build_graph(llm: Any, mcp_tools: list[Any]) -> Any:
    """Compile the LangGraph workflow with guardrails and MCP tools."""
    llm_with_tools = llm.bind_tools(mcp_tools) if mcp_tools else llm
    tool_node = ToolNode(mcp_tools)

    async def pii_guardrail_node(state: AgentState) -> dict[str, Any]:
        pii: PIIResult = redact_pii(state["user_query"])
        return {
            "sanitized_query": pii.redacted_text,
            "pii_detected": pii.detected,
            "pii_types": pii.types,
            "messages": [HumanMessage(content=pii.redacted_text)],
        }

    async def input_guardrail_node(state: AgentState) -> dict[str, Any]:
        verdict: InputGuardrailVerdict = await run_input_guardrail(
            llm, state["sanitized_query"]
        )
        return {
            "input_passed": verdict.passed,
            "input_reason": verdict.reason,
            "refusal_message": verdict.refusal_message,
        }

    def route_after_input_guardrail(state: AgentState) -> Literal["agent", "refuse"]:
        return "agent" if state["input_passed"] else "refuse"

    async def refuse_node(state: AgentState) -> dict[str, Any]:
        msg = state.get("refusal_message") or (
            "I can only answer questions about the Our Future Health documentation "
            "and cannot provide personal medical advice or process out-of-scope requests."
        )
        return {
            "final_answer": msg,
            "draft_answer": msg,
            "output_grounded": True,
            "output_has_citations": True,
            "output_reason": "Blocked by input guardrail.",
            "messages": [AIMessage(content=msg)],
        }

    async def agent_node(state: AgentState) -> dict[str, Any]:
        prompt_messages = [SystemMessage(content=AGENT_SYSTEM_PROMPT), *state["messages"]]
        response = await llm_with_tools.ainvoke(prompt_messages)
        tool_calls = getattr(response, "tool_calls", None) or []
        next_iter = state.get("tool_iterations", 0) + (1 if tool_calls else 0)
        return {
            "messages": [response],
            "tool_iterations": next_iter,
            "draft_answer": _extract_text(response.content),
        }

    def route_after_agent(state: AgentState) -> Literal["tools", "output_guardrail"]:
        last_msg = state["messages"][-1]
        tool_calls = getattr(last_msg, "tool_calls", None) or []
        if tool_calls and state.get("tool_iterations", 0) <= MAX_TOOL_ITERATIONS:
            return "tools"
        return "output_guardrail"

    async def output_guardrail_node(state: AgentState) -> dict[str, Any]:
        tool_outputs = [
            _extract_text(m.content)
            for m in state["messages"]
            if isinstance(m, ToolMessage)
        ]
        tool_context = "\n\n---\n\n".join(tool_outputs)
        verdict: OutputGuardrailVerdict = await run_output_guardrail(
            llm=llm,
            user_query=state["sanitized_query"],
            draft_answer=state["draft_answer"],
            tool_context=tool_context,
        )
        final_text = (
            verdict.revised_answer.strip()
            if verdict.revised_answer and not verdict.passed
            else state["draft_answer"]
        )
        return {
            "output_grounded": verdict.is_grounded,
            "output_has_citations": verdict.has_citations,
            "output_reason": verdict.reason,
            "final_answer": final_text,
        }

    graph = StateGraph(AgentState)
    graph.add_node("pii_guardrail", pii_guardrail_node)
    graph.add_node("input_guardrail", input_guardrail_node)
    graph.add_node("refuse", refuse_node)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.add_node("output_guardrail", output_guardrail_node)

    graph.add_edge(START, "pii_guardrail")
    graph.add_edge("pii_guardrail", "input_guardrail")
    graph.add_conditional_edges(
        "input_guardrail",
        route_after_input_guardrail,
        {"agent": "agent", "refuse": "refuse"},
    )
    graph.add_edge("refuse", END)
    graph.add_conditional_edges(
        "agent",
        route_after_agent,
        {"tools": "tools", "output_guardrail": "output_guardrail"},
    )
    graph.add_edge("tools", "agent")
    graph.add_edge("output_guardrail", END)

    return graph.compile()


async def run_agent_turn(
    *,
    user_query: str,
    chat_history: list[dict[str, str]],
    openrouter_api_key: str,
    model_name: str = DEFAULT_MODEL,
    tracker: LangfuseTracker | None = None,
    session_id: str | None = None,
    mcp_url: str = GITBOOK_MCP_URL,
) -> AgentResponse:
    """Execute one conversational turn against GitBook MCP + LangGraph + OpenRouter + Langfuse."""
    llm = ChatOpenAI(
        model=model_name,
        api_key=openrouter_api_key,
        base_url=OPENROUTER_BASE_URL,
        temperature=0.1,
        default_headers={
            "X-Title": "Our Future Health Docs Assistant",
        },
    )

    mcp_client = MultiServerMCPClient(
        {
            "our_future_health_docs": {
                "transport": "streamable_http",
                "url": mcp_url,
            }
        }
    )
    all_mcp_tools = await mcp_client.get_tools()
    # Defense-in-depth: only expose read-only documentation tools (exclude e.g. sendFeedback)
    mcp_tools = [t for t in all_mcp_tools if t.name in ALLOWED_MCP_TOOLS]
    compiled = build_graph(llm, mcp_tools)

    # Convert prior Streamlit chat turns into LangChain messages (keep last 6 messages)
    prior_messages: list[BaseMessage] = []
    for msg in chat_history[-6:]:
        role = msg.get("role")
        content = msg.get("content", "")
        if role == "user":
            prior_messages.append(HumanMessage(content=content))
        elif role == "assistant":
            prior_messages.append(AIMessage(content=content))

    trace_id = tracker.new_trace_id() if tracker and tracker.enabled else ""
    callbacks: list[Any] = []
    if tracker and tracker.enabled:
        handler = tracker.make_callback_handler(trace_id=trace_id)
        if handler is not None:
            callbacks.append(handler)

    run_config: dict[str, Any] = {
        "callbacks": callbacks,
        "metadata": {
            "langfuse_session_id": session_id or "streamlit-session",
            "model": model_name,
            "mcp_server": mcp_url,
        },
        "tags": ["our-future-health", "gitbook-mcp", "langgraph"],
    }

    initial_state: AgentState = {
        "messages": prior_messages,
        "user_query": user_query,
        "sanitized_query": user_query,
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

    result = await compiled.ainvoke(initial_state, config=run_config)

    # Collect MCP tool calls made during this turn (after prior_messages)
    new_messages = result["messages"][len(prior_messages) :]
    tool_summaries: list[ToolCallSummary] = []
    for msg in new_messages:
        for tc in getattr(msg, "tool_calls", None) or []:
            tool_summaries.append(
                ToolCallSummary(
                    name=str(tc.get("name", "unknown")),
                    args=dict(tc.get("args", {})),
                )
            )

    report = GuardrailReport(
        pii_detected=bool(result.get("pii_detected", False)),
        pii_types=list(result.get("pii_types", [])),
        input_passed=bool(result.get("input_passed", True)),
        input_reason=str(result.get("input_reason", "")),
        output_grounded=bool(result.get("output_grounded", True)),
        output_has_citations=bool(result.get("output_has_citations", True)),
        output_reason=str(result.get("output_reason", "")),
    )

    if tracker and tracker.enabled and trace_id:
        tracker.log_score(
            trace_id=trace_id,
            name="pii_detected",
            value=report.pii_detected,
            comment=", ".join(report.pii_types) if report.pii_types else "No PII detected",
        )
        tracker.log_score(
            trace_id=trace_id,
            name="input_guardrail_passed",
            value=report.input_passed,
            comment=report.input_reason,
        )
        tracker.log_score(
            trace_id=trace_id,
            name="output_grounded",
            value=report.output_grounded,
            comment=report.output_reason,
        )
        tracker.flush()

    return AgentResponse(
        answer=str(result.get("final_answer", "")),
        guardrails=report,
        tool_calls=tool_summaries,
        trace_id=trace_id,
    )
