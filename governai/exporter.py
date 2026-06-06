from __future__ import annotations

import json
import os
from typing import Any


def export_process_trace(process_trace: dict[str, Any] | None) -> None:
    """Send the full process trace to Phoenix as a single OTEL span."""
    if not process_trace:
        return
    if not (os.environ.get("PHOENIX_API_KEY") or "").strip():
        return

    from opentelemetry import trace as otel_trace
    from opentelemetry.trace import Status, StatusCode

    payload = json.dumps(process_trace, default=str)

    tracer = otel_trace.get_tracer("governai")
    with tracer.start_as_current_span("governai.process") as span:
        span.set_attribute("governai.trace_id", process_trace["trace_id"])
        span.set_attribute(
            "governai.initial_input",
            process_trace.get("initial_input") or process_trace.get("user_input", ""),
        )
        final_output = process_trace.get("final_output")
        if final_output is not None:
            span.set_attribute("governai.final_output", final_output)
        span.set_attribute("governai.user_input", process_trace.get("user_input", ""))
        span.set_attribute("governai.trace", payload)
        if process_trace.get("model"):
            span.set_attribute(
                "governai.model",
                json.dumps(process_trace["model"], default=str),
            )
        latency_ms = process_trace.get("latency_ms")
        if latency_ms is not None:
            span.set_attribute("governai.latency_ms", float(latency_ms))
        metadata = process_trace.get("metadata") or {}
        if metadata:
            span.set_attribute("governai.metadata", json.dumps(metadata, default=str))
            for key, value in metadata.items():
                if value is None:
                    continue
                attr_key = f"governai.metadata.{key}"
                if isinstance(value, (str, int, float, bool)):
                    span.set_attribute(attr_key, value)
                else:
                    span.set_attribute(attr_key, json.dumps(value, default=str))
        span.set_status(Status(StatusCode.OK))
