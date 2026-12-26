"""Protocol adapter registry (by adapter name from engine-*/config/eval.json)."""
from __future__ import annotations

from .base import BaseAdapter, CheckOutcome
from .llamacpp import LlamacppAdapter
from .strata import StrataAdapter
from .vllm import VllmAdapter

_ADAPTERS = {
    "llamacpp": LlamacppAdapter,
    "strata": StrataAdapter,
    "vllm": VllmAdapter,
}


def create_adapter(config: dict, client, key_error: str | None = None) -> BaseAdapter:
    name = config.get("adapter")
    cls = _ADAPTERS.get(name)
    if cls is None:
        raise ValueError(f"unknown adapter: {name!r}")
    return cls(config, client, key_error=key_error)


__all__ = ["BaseAdapter", "CheckOutcome", "LlamacppAdapter", "StrataAdapter", "VllmAdapter",
           "create_adapter"]
