"""smoke suite: health / auth / models / minimal chat / minimal streaming chat (+ engine extras).

See eval/SPEC.md §6.1. protocol.prompt_mode="none", no warmup: the first chat is the minimal
generation probe; only checks and reference wall/ttft timings are recorded (no performance stats).
"""
from __future__ import annotations

from .. import runtime
import time
from datetime import datetime

from ..adapters import create_adapter
from ..apikey import load_api_key
from ..engine_config import build_engine_meta
from ..http_client import HttpClient

# Only these optional request-row fields may be emitted by smoke checks (see request.schema.json).
ALLOWED_ROW_FIELDS = {"client_wall_s", "ttft_s", "predicted_n", "npredict", "prompt_n", "probe"}

__all__ = ["load_api_key", "resolve_checks", "run_smoke"]


def resolve_checks(config: dict, adapter) -> list[str]:
    node = (config.get("suites") or {}).get("smoke") or {}
    checks = node.get("checks")
    if checks is None:
        checks = list(adapter.default_checks)
    if (not isinstance(checks, list) or not checks
            or not all(isinstance(name, str) and name for name in checks)):
        raise ValueError("suites.smoke.checks must be a non-empty list of check names")
    ordered: list[str] = []
    seen: set[str] = set()
    for name in checks:
        if name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered


def run_smoke(config: dict, run_id: str, tag: str) -> tuple[dict, list[dict]]:
    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    t0 = time.monotonic()
    endpoint = config["endpoint"]
    key, key_error = load_api_key(endpoint.get("api_key_file"))
    client = HttpClient(endpoint["base_url"], api_key=key)
    adapter = create_adapter(config, client, key_error=key_error)
    checks = resolve_checks(config, adapter)

    rows: list[dict] = []
    failed: list[str] = []
    passed = 0
    for index, name in enumerate(checks):
        outcome = adapter.run_check(name)
        row = {
            "kind": "request",
            "run_id": run_id,
            "suite": "smoke",
            "case": "smoke",
            "trial": index,
            "name": name,
            "checks": {
                "exact_input_pass": None,
                "output_length_pass": None,
                "retrieval_pass": None,
                "passed": bool(outcome.passed),
            },
            "error": outcome.error,
        }
        for field_name, value in (outcome.fields or {}).items():
            if field_name not in ALLOWED_ROW_FIELDS:
                raise ValueError(f"adapter field not allowed in smoke request row: {field_name!r}")
            if value is not None:
                row[field_name] = value
        rows.append(row)
        if outcome.passed:
            passed += 1
        else:
            failed.append(name)

    duration = time.monotonic() - t0
    engine_meta = build_engine_meta(config, adapter.single_engine_meta() or {})

    summary = {
        "schema": "llm-eval/v1",
        "run": {
            "id": run_id,
            "suite": "smoke",
            "tag": tag,
            "started_at": started_at,
            "duration_s": round(duration, 3),
            "engine": engine_meta,
            "env": {"host": runtime.hostname()},
        },
        "protocol": {
            "prompt_mode": "none",
            "no_cache": {"method": "not_applicable_smoke", "verified": False},
            "temperature": 0,
            "seed": 42,
            "warmup": False,
            "metric_source": {"ttft_s": "client", "client_wall_s": "client"},
        },
        "cases": [
            {
                "case": "smoke",
                "params": {"checks": checks},
                "stats": {},
                "checks": {"passed": passed, "total": len(checks)},
            }
        ],
        "checks": {"passed": len(failed) == 0, "failed": failed},
    }
    return summary, rows
