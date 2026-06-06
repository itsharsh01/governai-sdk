from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from .exporter import export_process_trace
from .schema import DEFAULT_EVALUATIONS, EMPTY_TOKEN_USAGE, empty_trace


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_input(text: str) -> str:
    text = text.strip()
    for prefix in ("Human: ", "human: ", "User: ", "user: "):
        if text.startswith(prefix):
            return text[len(prefix) :].strip()
    return text


def _parse_tool_output(output: Any) -> Any:
    if isinstance(output, dict):
        return output
    if isinstance(output, str):
        try:
            return json.loads(output)
        except json.JSONDecodeError:
            return output
    return output


def normalize_document(doc: Any) -> dict[str, Any]:
    if isinstance(doc, dict):
        return {
            "content": doc.get("page_content") or doc.get("content", ""),
            "metadata": doc.get("metadata") or {},
        }
    return {
        "content": getattr(doc, "page_content", str(doc)),
        "metadata": getattr(doc, "metadata", None) or {},
    }


class TraceStore:
    """Single in-process trace for one agent run."""

    def __init__(self) -> None:
        self.current: dict[str, Any] | None = None
        self.last: dict[str, Any] | None = None
        self._started_at: float | None = None
        self._pending_metadata: dict[str, Any] = {}

    def merge_metadata(self, metadata: dict[str, Any] | None = None, /, **extra: Any) -> None:
        """Attach custom key/value metadata exported to Phoenix on finish."""
        merged: dict[str, Any] = {}
        if metadata:
            merged.update(metadata)
        merged.update(extra)
        clean = {k: v for k, v in merged.items() if v is not None and str(k).strip()}
        if not clean:
            return
        if self.current is None:
            self._pending_metadata.update(clean)
            return
        self.current.setdefault("metadata", {}).update(clean)

    def start(self, user_input: str, trace_id: str | None = None) -> dict[str, Any]:
        self._started_at = time.perf_counter()
        initial_input = normalize_input(user_input)
        self.current = empty_trace(
            trace_id or str(uuid.uuid4()),
            initial_input,
            timestamp=utc_now(),
        )
        if self._pending_metadata:
            self.current["metadata"].update(self._pending_metadata)
            self._pending_metadata.clear()
        return self.current

    def _ensure_started(self, user_input: str = "") -> dict[str, Any]:
        if self.current is None:
            return self.start(user_input)
        if user_input and not self.current.get("initial_input"):
            initial_input = normalize_input(user_input)
            self.current["initial_input"] = initial_input
            self.current["user_input"] = initial_input
        return self.current

    def set_final_output(self, output: str) -> None:
        self._writable_trace()["final_output"] = output

    def _writable_trace(self) -> dict[str, Any]:
        """Current in-flight trace, or last finished trace for post-run metadata."""
        if self.current is not None:
            return self.current
        if self.last is not None:
            return self.last
        return self._ensure_started()

    def set_user_input(self, user_input: str) -> None:
        initial_input = normalize_input(user_input)
        trace = self._ensure_started(user_input)
        trace["initial_input"] = initial_input
        trace["user_input"] = initial_input

    def set_model(self, *, provider: str | None = None, name: str | None = None, **extra: Any) -> None:
        trace = self._writable_trace()
        model = dict(trace.get("model") or {})
        if provider is not None:
            model["provider"] = provider
        if name is not None:
            model["name"] = name
        model.update(extra)
        trace["model"] = model or None

    def merge_token_usage(self, usage: dict[str, Any]) -> None:
        if not usage:
            return
        totals = self._ensure_started()["token_usage"]
        prompt = usage.get("prompt_tokens") or usage.get("input_tokens") or 0
        completion = usage.get("completion_tokens") or usage.get("output_tokens") or 0
        total = usage.get("total_tokens") or (prompt + completion)
        totals["prompt_tokens"] += int(prompt)
        totals["completion_tokens"] += int(completion)
        totals["total_tokens"] += int(total)

    def add_retrieved_docs(self, documents: list[Any]) -> None:
        trace = self._ensure_started()
        for doc in documents:
            trace["retrieved_docs"].append(normalize_document(doc))

    def set_evaluation(self, key: str, value: Any) -> None:
        if key not in DEFAULT_EVALUATIONS:
            raise KeyError(f"Unknown evaluation key: {key}")
        self._writable_trace()["evaluations"][key] = value

    def set_evaluations(self, **evaluations: Any) -> None:
        for key, value in evaluations.items():
            self.set_evaluation(key, value)

    def add_step(self, step: dict[str, Any]) -> None:
        if "timestamp" not in step:
            step["timestamp"] = utc_now()
        self._ensure_started().setdefault("steps", []).append(step)

    def get_trace(self) -> dict[str, Any] | None:
        return self.current or self.last

    def finish(self, *, export: bool = True) -> dict[str, Any] | None:
        trace = self.current
        if trace is None:
            return self.last

        if self._started_at is not None:
            trace["latency_ms"] = round((time.perf_counter() - self._started_at) * 1000, 2)
        trace["finished_at"] = utc_now()

        if export:
            export_process_trace(trace)
        self.last = trace
        self.current = None
        self._started_at = None
        return trace

    def clear(self) -> None:
        self.current = None
        self.last = None
        self._started_at = None
        self._pending_metadata.clear()


trace_store = TraceStore()
