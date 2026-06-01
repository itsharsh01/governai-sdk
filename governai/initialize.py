from __future__ import annotations

from .callbacks import GovernAICallbackHandler
from .instrumentation import setup_phoenix

_callback_handler: GovernAICallbackHandler | None = None


def initialize(*, setup_arize: bool = True) -> GovernAICallbackHandler:
    """Return the shared callback handler; optionally register Phoenix OTLP."""
    global _callback_handler

    if setup_arize:
        setup_phoenix()

    if _callback_handler is None:
        _callback_handler = GovernAICallbackHandler()

    return _callback_handler
