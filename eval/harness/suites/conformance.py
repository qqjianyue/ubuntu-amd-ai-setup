"""conformance suite: engine-specific interface-contract acceptance checks (SPEC §6.6).

Independent category alongside performance baselines and capability/precision:
only pass/fail + structural evidence, no performance stats, no cross-engine ranking.
Engine applicability and payload parameters come from ``suites.conformance`` in
``engine-*/config/eval.json``; ``checks`` lists applicable checks and
``not_applicable`` maps skipped checks to human-readable reasons.
"""
from __future__ import annotations

from .. import runtime
import time
from datetime import datetime

from ..adapters import create_adapter
from ..adapters.conformance import CONFORMANCE_CHECKS, DEFAULT_PARAMS
from ..apikey import load_api_key
from ..engine_config import build_engine_meta
from ..http_client import HttpClient

ALLOWED_ROW_FIELDS = {"contract"}

__all__ = ["run_conformance", "parse_suite_config"]


def parse_suite_config(config: dict) -> dict:
    """Validate suites.conformance and merge params with defaults before any request."""
    node = (config.get("suites") or {}).get("conformance") or {}
    checks = node.get("checks")
    if (not isinstance(checks, list) or not checks
            or not all(isinstance(name, str) and name for name in checks)):
        raise ValueError("suites.conformance.checks must be a non-empty list of check names")
    unknown = [name for name in checks if name not in CONFORMANCE_CHECKS]
    if unknown:
        raise ValueError(f"unknown conformance check(s): {', '.join(unknown)} "
                         f"(known: {', '.join(CONFORMANCE_CHECKS)})")
    if len(set(checks)) != len(checks):
        raise ValueError("suites.conformance.checks contains duplicate names")

    not_applicable = node.get("not_applicable") or {}
    if not isinstance(not_applicable, dict):
        raise ValueError("suites.conformance.not_applicable must be an object")
    overlap = sorted(set(checks) & set(not_applicable))
    if overlap:
        raise ValueError(f"conformance check(s) both in checks and not_applicable: {', '.join(overlap)}")
    bad_keys = [k for k in not_applicable if k not in CONFORMANCE_CHECKS]
    if bad_keys:
        raise ValueError(f"unknown check(s) in not_applicable: {', '.join(bad_keys)}")
    for key, reason in not_applicable.items():
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"not_applicable[{key!r}] must be a non-empty reason string")

    params = dict(DEFAULT_PARAMS)
    params.update(node.get("params") or {})
    for key in ("tool_count", "tool_desc_chars", "system_prompt_lines", "reasoning_max_tokens",
                "large_payload_rounds", "large_payload_chars_per_round"):
        if not isinstance(params[key], int) or isinstance(params[key], bool) or params[key] < (1 if key in ("tool_count", "reasoning_max_tokens", "large_payload_rounds") else 0):
            raise ValueError(f"conformance params.{key} must be a non-negative integer")
    for key in ("reasoning_effort_accepted", "reasoning_effort_rejected", "large_payload_max_tokens"):
        if not isinstance(params[key], list) or (key == "large_payload_max_tokens" and not params[key]):
            raise ValueError(f"conformance params.{key} must be a list"
                             + (" and non-empty" if key == "large_payload_max_tokens" else ""))
    for key in ("reasoning_effort_accepted", "reasoning_effort_rejected"):
        if not all(isinstance(v, str) and v for v in params[key]):
            raise ValueError(f"conformance params.{key} must contain non-empty strings")
    if not all(isinstance(v, int) and not isinstance(v, bool) and v >= 1
               for v in params["large_payload_max_tokens"]):
        raise ValueError("conformance params.large_payload_max_tokens must contain positive integers")
    if not isinstance(params["large_payload_include_tools"], bool):
        raise ValueError("conformance params.large_payload_include_tools must be a boolean")
    if "multimodal_video" in checks and not params.get("video_data_url"):
        raise ValueError("conformance params.video_data_url is required for multimodal_video")

    # Conservative ASCII-filler guard: do not send a payload that obviously exceeds max_context.
    approx = ((params["large_payload_chars_per_round"] * params["large_payload_rounds"]) // 4
              + max(params["large_payload_max_tokens"]))
    max_context = config["limits"]["max_context"]
    if "large_payload_multiturn" in checks and approx > max_context:
        raise ValueError(
            f"conformance large_payload_multiturn approx {approx} tokens > limits.max_context "
            f"{max_context}; reduce rounds/chars_per_round/max_tokens"
        )
    return {"checks": checks, "not_applicable": not_applicable, "params": params}


def run_conformance(config: dict, run_id: str, tag: str) -> tuple[dict, list[dict]]:
    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    t0 = time.monotonic()
    suite_cfg = parse_suite_config(config)
    endpoint = config["endpoint"]
    key, key_error = load_api_key(endpoint.get("api_key_file"))
    client = HttpClient(endpoint["base_url"], api_key=key)
    adapter = create_adapter(config, client, key_error=key_error)
    adapter.validate_conformance_config(suite_cfg)

    checks = suite_cfg["checks"]
    rows: list[dict] = []
    failed: list[str] = []
    passed = 0
    for index, name in enumerate(checks):
        outcome = adapter.run_conformance_check(name, suite_cfg["params"])
        row = {
            "kind": "request",
            "run_id": run_id,
            "suite": "conformance",
            "case": "conformance",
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
                raise ValueError(f"adapter field not allowed in conformance request row: {field_name!r}")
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
            "suite": "conformance",
            "category": "conformance",
            "tag": tag,
            "started_at": started_at,
            "duration_s": round(duration, 3),
            "engine": engine_meta,
            "env": {"host": runtime.hostname()},
        },
        "protocol": {
            "prompt_mode": "none",
            "no_cache": {"method": "not_applicable_conformance", "verified": False},
            "warmup": False,
            "metric_source": {},
        },
        "cases": [
            {
                "case": "conformance",
                "params": {
                    "checks": checks,
                    "not_applicable": suite_cfg["not_applicable"],
                    "params": suite_cfg["params"],
                },
                "stats": {},
                "checks": {"passed": passed, "total": len(checks)},
            }
        ],
        "checks": {"passed": len(failed) == 0, "failed": failed},
        "reference": "eval/SPEC.md §6.6（接口契约 conformance：仅 pass/fail，不进性能套件，不做跨引擎排名）",
    }
    return summary, rows
