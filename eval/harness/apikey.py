"""Read the endpoint API key in-process.

The key is returned to the caller and kept in memory (Bearer header); it is never
logged, written to results, or passed on a command line.

In split mode ``cli.py`` injects the key fetched via SSH (or local env/file)
into ``runtime``; without that context (offline tests) ``api_key_file`` is read
relative to the current user's home directory.
"""
from __future__ import annotations

from pathlib import Path

from . import runtime


def load_api_key(api_key_file: str | None) -> tuple[str | None, str | None]:
    """Read the API key. Returns (key, error); error is a reason string only.

    Runtime-injected key takes precedence; otherwise read ``api_key_file`` with
    relative paths resolved under the current user's home directory.
    """
    ctx = runtime.get()
    if ctx.api_key:
        return ctx.api_key, None
    if not api_key_file:
        return None, "endpoint.api_key_file is empty"
    path = Path(api_key_file).expanduser()
    if not path.is_absolute():
        path = Path.home() / path
    try:
        raw = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None, f"cannot read api_key_file: {api_key_file}"
    if not raw or raw.lower() == "none":
        return None, f"api_key_file is empty: {api_key_file}"
    return raw, None
