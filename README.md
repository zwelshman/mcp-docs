# Our Future Health Docs Assistant (MCP + LangGraph + OpenRouter + Langfuse + Guardrails)

A Streamlit chat assistant for the [Our Future Health documentation](https://ourfuturehealth.gitbook.io/our-future-health), configured for deployment on **Render** with server-side `.env` / environment secrets.

## Architecture

- **MCP Client (`langchain-mcp-adapters`)**: Connects directly to GitBook's live Streamable HTTP MCP server (`https://ourfuturehealth.gitbook.io/our-future-health/~gitbook/mcp`), using read-only `searchDocumentation` and `getPage` — always up to date with zero local indexing.
- **Orchestration (`LangGraph`)**: Explicit `StateGraph` pipeline:
  `START -> pii_guardrail -> input_guardrail -> (refuse | agent <-> tools -> output_guardrail) -> END`
- **Model (`OpenRouter`)**: Uses `ChatOpenAI` pointed at `https://openrouter.ai/api/v1` with `OPENROUTER_API_KEY` loaded from `.env` (or Render Environment Variables). Defaults to `nvidia/nemotron-3.5-lightning:free`.
- **Layered Guardrails**:
  1. Deterministic regex PII scrubbing (UK NHS number with Mod-11 validation, UK NI number, email, UK phone, credit card) before any LLM call.
  2. Structured-output LLM input judge (topic scope, prompt-injection defense, no personal medical/clinical advice).
  3. Structured-output LLM output grounding verifier (checks claims against MCP tool outputs and preserves source links).
- **Observability (`Langfuse`)**:
  - Full LangGraph span/token/tool tracing via `langfuse.langchain.CallbackHandler`.
  - Automatic Langfuse scores for `pii_detected`, `input_guardrail_passed`, and `output_grounded`.
  - Streamlit thumbs-up/down `user_feedback` scores linked to each trace.
  - Gracefully disabled if Langfuse keys are not configured.

## Quickstart with `uv`

```bash
cd /home/zach/Documents/antigravity/apps/OFapp
uv sync
cp .env.example .env
# Edit .env and set OPENROUTER_API_KEY (plus optional LANGFUSE_* keys)
uv run streamlit run app.py
```

## Run Tests

```bash
uv run pytest
```

## Hosting on Render

This project includes a [render.yaml](render.yaml) Blueprint:

1. Push this folder to a GitHub repository.
2. In the [Render Dashboard](https://dashboard.render.com/), choose **New -> Blueprint** (or **New -> Web Service**) and connect your repo.
   - **Build Command:** `pip install uv && uv sync --no-dev`
   - **Start Command:** `uv run streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`
3. In Render **Environment Variables**, set:
   - `OPENROUTER_API_KEY` *(required)*
   - `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST` *(optional)*
