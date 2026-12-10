"""Langfuse observability helpers with graceful no-op fallback when keys are unset."""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from typing import Any


@dataclass
class LangfuseConfig:
    """Resolved Langfuse credentials."""

    public_key: str = ""
    secret_key: str = ""
    host: str = "https://cloud.langfuse.com"

    @property
    def enabled(self) -> bool:
        return bool(self.public_key and self.secret_key)


def load_langfuse_config(secrets: dict[str, Any] | None = None) -> LangfuseConfig:
    """Read Langfuse credentials from Streamlit secrets first, then environment variables."""
    secrets = secrets or {}
    public_key = str(
        secrets.get("LANGFUSE_PUBLIC_KEY") or os.getenv("LANGFUSE_PUBLIC_KEY") or ""
    ).strip()
    secret_key = str(
        secrets.get("LANGFUSE_SECRET_KEY") or os.getenv("LANGFUSE_SECRET_KEY") or ""
    ).strip()
    host = str(
        secrets.get("LANGFUSE_HOST")
        or secrets.get("LANGFUSE_BASE_URL")
        or os.getenv("LANGFUSE_HOST")
        or os.getenv("LANGFUSE_BASE_URL")
        or "https://cloud.langfuse.com"
    ).strip()
    return LangfuseConfig(public_key=public_key, secret_key=secret_key, host=host)


class LangfuseTracker:
    """Thin wrapper around Langfuse v3 SDK for LangGraph tracing, guardrail scores, and feedback."""

    def __init__(self, cfg: LangfuseConfig) -> None:
        self.cfg = cfg
        self._client: Any = None
        if cfg.enabled:
            # Ensure env vars are populated for Langfuse v3 CallbackHandler
            os.environ["LANGFUSE_PUBLIC_KEY"] = cfg.public_key
            os.environ["LANGFUSE_SECRET_KEY"] = cfg.secret_key
            os.environ["LANGFUSE_HOST"] = cfg.host
            os.environ["LANGFUSE_BASE_URL"] = cfg.host
            try:
                from langfuse import Langfuse

                self._client = Langfuse(
                    public_key=cfg.public_key,
                    secret_key=cfg.secret_key,
                    host=cfg.host,
                )
            except Exception:
                self._client = None

    @property
    def enabled(self) -> bool:
        return self._client is not None

    def new_trace_id(self) -> str:
        """Generate a 32-char hex trace ID compatible with OpenTelemetry / Langfuse v3."""
        return uuid.uuid4().hex

    def make_callback_handler(self, trace_id: str | None = None) -> Any | None:
        """Create a LangChain/LangGraph CallbackHandler for a single turn."""
        if not self.enabled:
            return None
        try:
            from langfuse.langchain import CallbackHandler

            if trace_id:
                try:
                    return CallbackHandler(trace_context={"trace_id": trace_id})
                except TypeError:
                    return CallbackHandler()
            return CallbackHandler()
        except Exception:
            return None

    def log_score(
        self,
        *,
        trace_id: str,
        name: str,
        value: float | int | bool,
        comment: str = "",
    ) -> None:
        """Attach a numeric/boolean score (guardrail verdict or user feedback) to a trace."""
        if not self.enabled or not trace_id:
            return
        numeric_value = float(int(value)) if isinstance(value, bool) else float(value)
        try:
            if hasattr(self._client, "create_score"):
                self._client.create_score(
                    trace_id=trace_id,
                    name=name,
                    value=numeric_value,
                    comment=comment or None,
                )
            elif hasattr(self._client, "score"):
                self._client.score(
                    trace_id=trace_id,
                    name=name,
                    value=numeric_value,
                    comment=comment or None,
                )
            self._client.flush()
        except Exception:
            # Never break the user chat flow if telemetry fails
            pass

    def flush(self) -> None:
        if self._client is not None:
            try:
                self._client.flush()
            except Exception:
                pass
