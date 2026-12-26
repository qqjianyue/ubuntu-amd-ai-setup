"""Process-wide runtime context for split local-eval / remote-collect execution.

``cli.py run`` always executes the harness on the local client: HTTP requests go
to ``endpoint.client_base_url`` (or the LAN host derived from config/ubuntu.conf),
the API key is held in memory only, and target-host ``/proc`` + ``/sys`` evidence is
supplied by a remote collector over SSH. Only that collector runs on the target.

Keeping this context in one module lets suites, adapters, the resource sampler
and the API-key loader stay unchanged: with no context configured (unit tests and
the in-process ``run-local`` entry point), everything behaves as before.
"""
from __future__ import annotations

import socket
from dataclasses import dataclass
from typing import Any, Callable

__all__ = ["RuntimeContext", "configure", "reset", "get", "hostname"]


@dataclass
class RuntimeContext:
    mode: str = "direct"           # "direct" = no split context (tests); "local" = local eval + remote collect
    target_host: str | None = None  # target hostname for summary.run.env.host
    base_url: str | None = None     # effective endpoint URL for this run
    api_key: str | None = None      # in-memory only; never printed or written to results
    sample_feed: Any = None         # optional SampleFeed (see remote_exec.py)
    probe_collector: Callable[[str], dict] | None = None
    notes: str | None = None        # optional note for summary.run.env.notes


_CTX = RuntimeContext()


def configure(**kwargs) -> RuntimeContext:
    """Set runtime fields for the current in-process run."""
    global _CTX
    for key, value in kwargs.items():
        if not hasattr(_CTX, key):
            raise ValueError(f"unknown runtime field: {key!r}")
        setattr(_CTX, key, value)
    return _CTX


def reset() -> None:
    """Clear all runtime fields (especially the API key) after a run."""
    global _CTX
    _CTX.api_key = None
    _CTX = RuntimeContext()


def get() -> RuntimeContext:
    return _CTX


def hostname() -> str:
    """Target hostname when configured, otherwise the local host (legacy/tests)."""
    return _CTX.target_host or socket.gethostname()
