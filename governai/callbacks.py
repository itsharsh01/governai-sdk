from __future__ import annotations

import time
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from .trace_store import (
    _parse_tool_output,
    normalize_document,
    normalize_input,
    trace_store,
    utc_now,
)


def _extract_user_input(inputs: Any) -> str:
    if isinstance(inputs, dict):
        for key in ("input", "question", "query", "messages", "user_input"):
            if key in inputs:
                value = inputs[key]
                if isinstance(value, str):
                    return value
                return str(value)
        if len(inputs) == 1:
            return str(next(iter(inputs.values())))
    return normalize_input(str(inputs))


def _extract_chain_output(outputs: Any) -> str:
    if isinstance(outputs, dict):
        for key in ("output", "answer", "result", "text", "content"):
            if key in outputs:
                value = outputs[key]
                if isinstance(value, str):
                    return value
                return str(value)
        if len(outputs) == 1:
            return str(next(iter(outputs.values())))
    if isinstance(outputs, str):
        return outputs
    return str(outputs)


def _extract_llm_response(response: LLMResult) -> str:
    try:
        generation = response.generations[0][0]
        if hasattr(generation, "message") and generation.message is not None:
            content = generation.message.content
            if isinstance(content, str):
                return content
            return str(content)
        if hasattr(generation, "text") and generation.text:
            return generation.text
    except (IndexError, AttributeError):
        pass
    return str(response)


def _extract_token_usage(response: LLMResult) -> dict[str, int]:
    usage: dict[str, int] = {}

    if response.llm_output:
        raw = response.llm_output.get("token_usage") or {}
        usage["prompt_tokens"] = raw.get("prompt_tokens") or raw.get("input_tokens") or 0
        usage["completion_tokens"] = raw.get("completion_tokens") or raw.get("output_tokens") or 0
        usage["total_tokens"] = raw.get("total_tokens") or 0

    try:
        generation = response.generations[0][0]
        message = getattr(generation, "message", None)
        meta = getattr(message, "usage_metadata", None) if message else None
        if meta:
            usage["prompt_tokens"] = usage.get("prompt_tokens") or getattr(
                meta, "input_tokens", 0
            ) or meta.get("input_tokens", 0)
            usage["completion_tokens"] = usage.get("completion_tokens") or getattr(
                meta, "output_tokens", 0
            ) or meta.get("output_tokens", 0)
            usage["total_tokens"] = usage.get("total_tokens") or getattr(
                meta, "total_tokens", 0
            ) or meta.get("total_tokens", 0)
        gen_info = getattr(generation, "generation_info", None) or {}
        if isinstance(gen_info, dict):
            raw = gen_info.get("usage_metadata") or gen_info.get("token_usage") or {}
            if raw:
                usage["prompt_tokens"] = usage.get("prompt_tokens") or raw.get(
                    "prompt_token_count", raw.get("prompt_tokens", 0)
                )
                usage["completion_tokens"] = usage.get("completion_tokens") or raw.get(
                    "candidates_token_count", raw.get("completion_tokens", 0)
                )
                usage["total_tokens"] = usage.get("total_tokens") or raw.get(
                    "total_token_count", raw.get("total_tokens", 0)
                )
    except (IndexError, AttributeError):
        pass

    if not usage.get("total_tokens") and (usage.get("prompt_tokens") or usage.get("completion_tokens")):
        usage["total_tokens"] = usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)

    return {k: int(v) for k, v in usage.items() if v}


def _extract_model_info(serialized: dict[str, Any] | None, **kwargs: Any) -> dict[str, Any]:
    serialized = serialized or {}
    invocation = kwargs.get("invocation_params") or {}
    metadata = kwargs.get("metadata") or {}

    model_name = (
        invocation.get("model")
        or invocation.get("model_name")
        or metadata.get("ls_model_name")
        or serialized.get("name")
    )
    provider = (
        metadata.get("ls_provider")
        or invocation.get("provider")
        or serialized.get("id", [None])[0] if isinstance(serialized.get("id"), list) else None
    )

    info: dict[str, Any] = {}
    if provider:
        info["provider"] = str(provider)
    if model_name:
        info["name"] = str(model_name)
    return info


class GovernAICallbackHandler(BaseCallbackHandler):

    def __init__(self) -> None:
        super().__init__()
        self._tool_runs: dict[str, str] = {}
        self._run_timers: dict[str, float] = {}
        self._root_chain_depth = 0

    def _start_timer(self, run_id: str) -> None:
        self._run_timers[str(run_id)] = time.perf_counter()

    def _latency_ms(self, run_id: str) -> float | None:
        started = self._run_timers.pop(str(run_id), None)
        if started is None:
            return None
        return round((time.perf_counter() - started) * 1000, 2)

    def on_chain_start(
        self,
        serialized,
        inputs,
        run_id,
        parent_run_id=None,
        **kwargs,
    ):
        if parent_run_id is None:
            self._root_chain_depth += 1
            if self._root_chain_depth == 1:
                trace_store.start(_extract_user_input(inputs))

    def on_chain_end(
        self,
        outputs,
        run_id,
        parent_run_id=None,
        **kwargs,
    ):
        if parent_run_id is None:
            self._root_chain_depth = max(0, self._root_chain_depth - 1)
            if self._root_chain_depth == 0:
                if outputs is not None:
                    trace_store.set_final_output(_extract_chain_output(outputs))
                trace_store.finish()

    def on_llm_start(
        self,
        serialized,
        prompts,
        run_id,
        parent_run_id=None,
        **kwargs,
    ):
        user_input = normalize_input(prompts[0] if prompts else "")
        trace_store._ensure_started(user_input)
        model_info = _extract_model_info(serialized, **kwargs)
        if model_info:
            trace_store.set_model(**model_info)
        self._start_timer(run_id)

    def on_llm_end(
        self,
        response,
        run_id,
        parent_run_id=None,
        **kwargs,
    ):
        token_usage = _extract_token_usage(response)
        if token_usage:
            trace_store.merge_token_usage(token_usage)

        llm_text = _extract_llm_response(response)
        trace_store.set_final_output(llm_text)

        step: dict[str, Any] = {
            "type": "llm_response",
            "response": llm_text,
            "timestamp": utc_now(),
            "token_usage": token_usage or None,
        }
        latency = self._latency_ms(run_id)
        if latency is not None:
            step["latency_ms"] = latency

        trace_store.add_step(step)

        if parent_run_id is None and self._root_chain_depth == 0:
            trace_store.finish()

    def on_tool_start(
        self,
        serialized,
        input_str,
        run_id,
        parent_run_id=None,
        **kwargs,
    ):
        tool_name = (serialized or {}).get("name", "unknown")
        self._tool_runs[str(run_id)] = tool_name
        self._start_timer(run_id)

        step: dict[str, Any] = {
            "type": "tool_call",
            "tool": tool_name,
            "timestamp": utc_now(),
        }
        if input_str:
            step["input"] = input_str
        trace_store.add_step(step)

    def on_tool_end(
        self,
        output,
        run_id,
        parent_run_id=None,
        **kwargs,
    ):
        tool_name = self._tool_runs.pop(str(run_id), "unknown")
        step: dict[str, Any] = {
            "type": "tool_response",
            "tool": tool_name,
            "output": _parse_tool_output(output),
            "timestamp": utc_now(),
        }
        latency = self._latency_ms(run_id)
        if latency is not None:
            step["latency_ms"] = latency
        trace_store.add_step(step)

    def on_retriever_start(
        self,
        serialized,
        query,
        run_id,
        parent_run_id=None,
        **kwargs,
    ):
        trace_store._ensure_started()
        self._start_timer(run_id)
        self._tool_runs[str(run_id)] = (serialized or {}).get("name", "retriever")

    def on_retriever_end(
        self,
        documents,
        run_id,
        parent_run_id=None,
        **kwargs,
    ):
        docs = [normalize_document(doc) for doc in (documents or [])]
        if docs:
            trace_store.add_retrieved_docs(documents or [])

        step: dict[str, Any] = {
            "type": "retrieval",
            "retriever": self._tool_runs.pop(str(run_id), "retriever"),
            "doc_count": len(docs),
            "timestamp": utc_now(),
        }
        latency = self._latency_ms(run_id)
        if latency is not None:
            step["latency_ms"] = latency
        trace_store.add_step(step)
