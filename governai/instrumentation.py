"""Phoenix / Arize OTLP setup (same env vars as gemini-hackathon)."""

from __future__ import annotations

import os
from typing import Any

_provider: Any | None = None


def _normalize_otlp_endpoint(endpoint: str) -> str:
    endpoint = endpoint.rstrip("/")
    if endpoint.endswith("/v1/traces"):
        return endpoint
    return f"{endpoint}/v1/traces"


def _setup_otlp(project_name: str) -> Any:
    from opentelemetry import trace as otel_trace
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor

    endpoint = os.environ["PHOENIX_COLLECTOR_ENDPOINT"].strip()
    api_key = os.environ["PHOENIX_API_KEY"].strip()

    resource = Resource.create(
        {
            "openinference.project.name": project_name,
            "service.name": project_name,
        }
    )
    provider = TracerProvider(resource=resource)
    exporter = OTLPSpanExporter(
        endpoint=_normalize_otlp_endpoint(endpoint),
        headers={"authorization": f"Bearer {api_key}"},
    )
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    otel_trace.set_tracer_provider(provider)
    return provider


def setup_phoenix() -> Any | None:
    """Send traces to Phoenix Cloud when env vars are configured."""
    global _provider
    if _provider is not None:
        return _provider
    if not (os.environ.get("PHOENIX_API_KEY") or "").strip():
        return None
    if not (os.environ.get("PHOENIX_COLLECTOR_ENDPOINT") or "").strip():
        return None

    project_name = os.environ.get("PHOENIX_PROJECT_NAME", "governai")

    try:
        from phoenix.otel import register

        _provider = register(
            project_name=project_name,
            batch=False,
            auto_instrument=False,
            verbose=False,
        )
        return _provider
    except ImportError:
        _provider = _setup_otlp(project_name)
        return _provider
