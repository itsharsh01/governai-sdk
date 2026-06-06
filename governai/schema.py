from __future__ import annotations

from copy import deepcopy
from typing import Any

DEFAULT_EVALUATIONS: dict[str, Any] = {
    "hallucination": None,
    "pii_risk": None,
    "prompt_injection": None,
    "compliance": None,
}

EMPTY_TOKEN_USAGE: dict[str, int] = {
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "total_tokens": 0,
}


def empty_trace(trace_id: str, initial_input: str, *, timestamp: str) -> dict[str, Any]:
    return {
        "trace_id": trace_id,
        "initial_input": initial_input,
        "final_output": None,
        "user_input": initial_input,
        "timestamp": timestamp,
        "finished_at": None,
        "latency_ms": None,
        "model": None,
        "token_usage": deepcopy(EMPTY_TOKEN_USAGE),
        "retrieved_docs": [],
        "steps": [],
        "evaluations": deepcopy(DEFAULT_EVALUATIONS),
        "metadata": {},
    }
