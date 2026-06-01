import uuid

from .trace_store import trace_store


class Tracer:

    @staticmethod
    def create_trace_id() -> str:
        return str(uuid.uuid4())

    @staticmethod
    def start(user_input: str, trace_id: str | None = None) -> dict:
        return trace_store.start(user_input, trace_id=trace_id)
