"""single suite: cold single-stream prefill + decode via streaming APIs (SPEC §6.2).

All three engines issue a streaming request per trial:
  Avalon  POST /completion (native SSE, token ids, cache_prompt=false)
  Strata  POST /v1/chat/completions (SSE, exact-length text, enable_thinking=false)
  vLLM    POST /v1/completions (SSE, token ids, cache_salt, stream_options.include_usage)

Adapters only build inputs, talk HTTP and extract raw facts; this suite owns
orchestration, assertions (§5.5), metric formulas (metrics.py), aggregation and the
result rows/summary.
"""
from __future__ import annotations

from .. import runtime
import time
from datetime import datetime

from .. import metrics, prompts
from ..adapters import create_adapter
from ..apikey import load_api_key
from ..engine_config import build_engine_meta
from ..http_client import HttpClient
from ..sampler import ResourceSampler


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_suite_config(config: dict) -> dict:
    node = (config.get("suites") or {}).get("single")
    if not isinstance(node, dict):
        raise ValueError("suites.single is missing or not an object")
    prompt_mode = node.get("prompt_mode")
    if prompt_mode not in ("token_ids", "text_exact"):
        raise ValueError(
            f"suites.single.prompt_mode must be 'token_ids' or 'text_exact', got {prompt_mode!r}"
        )
    retrieval = node.get("retrieval", "none")
    if retrieval not in ("none", "codes"):
        raise ValueError(f"suites.single.retrieval must be 'none' or 'codes', got {retrieval!r}")
    if prompt_mode == "token_ids" and retrieval != "none":
        raise ValueError("suites.single: prompt_mode=token_ids requires retrieval=none")
    npredict = node.get("npredict", 256)
    if not _is_int(npredict) or npredict < 1:
        raise ValueError(f"suites.single.npredict must be a positive integer, got {npredict!r}")
    repeats = node.get("repeats", 3)
    if not _is_int(repeats) or repeats < 1:
        raise ValueError(f"suites.single.repeats must be a positive integer, got {repeats!r}")
    raw_cases = node.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError("suites.single.cases must be a non-empty list")
    cases: list[dict] = []
    seen: set[str] = set()
    for item in raw_cases:
        if not isinstance(item, dict):
            raise ValueError("suites.single.cases entries must be objects")
        name = item.get("name")
        tokens = item.get("tokens")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"suites.single case name must be a non-empty string: {name!r}")
        if name in seen:
            raise ValueError(f"duplicate suites.single case name: {name!r}")
        seen.add(name)
        if not _is_int(tokens) or tokens < 1:
            raise ValueError(f"suites.single case {name!r} tokens must be a positive integer")
        case_repeats = item.get("repeats", repeats)
        if not _is_int(case_repeats) or case_repeats < 1:
            raise ValueError(f"suites.single case {name!r} repeats must be a positive integer")
        cases.append({"name": name, "tokens": tokens, "repeats": case_repeats})
    max_context = (config.get("limits") or {}).get("max_context")
    if not _is_int(max_context) or max_context < 1:
        raise ValueError("limits.max_context must be a positive integer")
    max_tokens = max(case["tokens"] for case in cases)
    needed = max_tokens + npredict
    if needed > max_context:
        raise ValueError(
            f"single max(tokens)+npredict ({max_tokens}+{npredict}={needed}) exceeds "
            f"limits.max_context ({max_context})"
        )
    return {
        "prompt_mode": prompt_mode,
        "retrieval": retrieval,
        "npredict": npredict,
        "repeats": repeats,
        "cases": cases,
    }


def _base_row(run_id: str, case: dict, trial: int, npredict: int, retrieval: str) -> dict:
    return {
        "kind": "request",
        "run_id": run_id,
        "suite": "single",
        "case": case["name"],
        "trial": trial,
        "name": f"{case['name']}-r{trial}",
        "stream": 1,
        "input_tokens_target": case["tokens"],
        "prompt_tokens_sent": None,
        "prompt_n": None,
        "cache_n": None,
        "no_cache_verified": None,
        "predicted_n": None,
        "npredict": npredict,
        "prefill_ms": None,
        "prefill_tok_s": None,
        "decode_ms": None,
        "decode_tok_s": None,
        "decode_step_tok_s": None,
        "e2e_tok_s": None,
        "client_wall_s": None,
        "ttft_s": None,
        "draft_n": None,
        "draft_n_accepted": None,
        "draft_accept_rate": None,
        "mean_accept_len": None,
        "true_decode_steps": None,
        "vram_before_bytes": None,
        "vram_peak_bytes": None,
        "vram_total_bytes": None,
        "vram_cards": None,
        "mem_available_before_bytes": None,
        "mem_available_min_bytes": None,
        "checks": {
            "exact_input_pass": False,
            "output_length_pass": False,
            "retrieval_pass": retrieval == "none",
            "passed": False,
        },
        "error": None,
    }


def _evaluate_checks(facts, prepared, target: int, npredict: int, retrieval: str) -> dict:
    exact_input = bool(
        prepared.prompt_tokens_sent == target
        and facts.prompt_tokens_sent == target
        and facts.prompt_n == target
        and (facts.usage_prompt_tokens is None or facts.usage_prompt_tokens == target)
        and facts.no_cache_verified is True
    )
    output_length = bool(
        facts.predicted_n == npredict
        and (facts.usage_completion_tokens is None or facts.usage_completion_tokens == npredict)
    )
    if retrieval == "none":
        retrieval_pass = True
    else:
        codes = prompts.expected_codes(retrieval)
        retrieval_pass = bool(codes and all(code in facts.text for code in codes))
    return {
        "exact_input_pass": exact_input,
        "output_length_pass": output_length,
        "retrieval_pass": retrieval_pass,
        "passed": bool(exact_input and output_length and retrieval_pass),
    }


def _failure_reason(checks: dict, facts, target: int, npredict: int, retrieval: str) -> str:
    reasons: list[str] = []
    if not checks["exact_input_pass"]:
        reasons.append(
            f"exact_input_pass failed (target={target}, prompt_tokens_sent={facts.prompt_tokens_sent}, "
            f"prompt_n={facts.prompt_n}, usage_prompt_tokens={facts.usage_prompt_tokens}, "
            f"cache_n={facts.cache_n}, no_cache_verified={facts.no_cache_verified})"
        )
    if not checks["output_length_pass"]:
        reasons.append(
            f"output_length_pass failed (npredict={npredict}, predicted_n={facts.predicted_n}, "
            f"usage_completion_tokens={facts.usage_completion_tokens})"
        )
    if not checks["retrieval_pass"]:
        missing = [code for code in prompts.expected_codes(retrieval) if code not in facts.text]
        reasons.append("retrieval_pass failed (missing codes: " + ", ".join(missing) + ")")
    return ("; ".join(reasons))[:400]


def _fill_metrics(row: dict, facts) -> None:
    row["prompt_tokens_sent"] = facts.prompt_tokens_sent
    row["prompt_n"] = facts.prompt_n
    row["cache_n"] = facts.cache_n
    row["no_cache_verified"] = facts.no_cache_verified
    row["predicted_n"] = facts.predicted_n
    row["prefill_ms"] = metrics.round_ms(facts.prefill_ms)
    row["decode_ms"] = metrics.round_ms(facts.decode_ms)
    row["prefill_tok_s"] = metrics.round_metric(
        "prefill_tok_s", metrics.prefill_tok_s(facts.prompt_n, facts.prefill_ms)
    )
    row["decode_tok_s"] = metrics.round_metric(
        "decode_tok_s", metrics.decode_tok_s(facts.predicted_n, facts.decode_ms)
    )
    row["true_decode_steps"] = metrics.true_decode_steps(
        facts.predicted_n, facts.draft_n_accepted
    )
    row["decode_step_tok_s"] = metrics.round_metric(
        "decode_step_tok_s",
        metrics.decode_step_tok_s(facts.predicted_n, facts.draft_n_accepted, facts.decode_ms),
    )
    row["e2e_tok_s"] = metrics.round_metric(
        "e2e_tok_s", metrics.e2e_tok_s(facts.predicted_n, facts.client_wall_s)
    )
    row["client_wall_s"] = (
        round(facts.client_wall_s, 3) if facts.client_wall_s is not None else None
    )
    row["ttft_s"] = round(facts.ttft_s, 3) if facts.ttft_s is not None else None
    row["draft_n"] = facts.draft_n
    row["draft_n_accepted"] = facts.draft_n_accepted
    row["draft_accept_rate"] = metrics.round_metric(
        "draft_accept_rate", metrics.draft_accept_rate(facts.draft_n_accepted, facts.draft_n)
    )
    row["mean_accept_len"] = metrics.round_metric(
        "mean_accept_len",
        metrics.mean_accept_len(facts.predicted_n, facts.draft_n_accepted, facts.draft_steps),
    )


def _case_stats(case_rows: list[dict]) -> dict:
    passed_rows = [row for row in case_rows if row["checks"]["passed"]]
    stats: dict = {}
    for field in metrics.STAT_FIELDS:
        values = metrics.collect_stat_values(passed_rows, field)
        if values:
            stats[field] = metrics.aggregate(values, metrics.METRIC_DIGITS[field])
    return stats


def _run_trial(adapter, run_id: str, case_index: int, case: dict, trial: int,
               suite_cfg: dict, tag: str) -> dict:
    target = case["tokens"]
    npredict = suite_cfg["npredict"]
    retrieval = suite_cfg["retrieval"]
    prompt_mode = suite_cfg["prompt_mode"]
    row = _base_row(run_id, case, trial, npredict, retrieval)
    seed = prompts.trial_seed(case_index, trial)
    trial_tag = f"{tag}-{case['name']}-r{trial}"
    try:
        prepared = adapter.prepare_single_prompt(
            target, trial, trial_tag, seed, npredict, prompt_mode, retrieval
        )
    except Exception as exc:  # noqa: BLE001 - record trial failure and continue
        row["error"] = f"prepare_prompt failed: {type(exc).__name__}: {exc}"[:400]
        return row

    sampler = ResourceSampler()
    sampler.start()
    facts = None
    exec_error = None
    try:
        facts = adapter.execute_single(prepared, npredict)
    except Exception as exc:  # noqa: BLE001 - record trial failure and continue
        exec_error = f"{type(exc).__name__}: {exc}"
    finally:
        sampler.stop()
    row["vram_before_bytes"] = sampler.vram_before_bytes()
    row["vram_peak_bytes"] = sampler.vram_peak_bytes()
    row["vram_total_bytes"] = sampler.vram_total_bytes()
    row["vram_cards"] = sampler.vram_cards_summary()
    row["mem_available_before_bytes"] = sampler.mem_available_before_bytes()
    row["mem_available_min_bytes"] = sampler.mem_available_min_bytes()
    row["prompt_tokens_sent"] = prepared.prompt_tokens_sent

    if exec_error is not None or facts is None:
        row["error"] = exec_error[:400] if exec_error else "no facts returned"
        return row

    _fill_metrics(row, facts)
    checks = _evaluate_checks(facts, prepared, target, npredict, retrieval)
    row["checks"] = checks
    if not checks["passed"]:
        row["error"] = _failure_reason(checks, facts, target, npredict, retrieval)
    return row


def run_single(config: dict, run_id: str, tag: str) -> tuple[dict, list[dict]]:
    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    t0 = time.monotonic()
    endpoint = config["endpoint"]
    key, key_error = load_api_key(endpoint.get("api_key_file"))
    if key_error:
        raise RuntimeError(f"api key unavailable: {key_error}")
    client = HttpClient(endpoint["base_url"], api_key=key)
    adapter = create_adapter(config, client, key_error=None)
    suite_cfg = _parse_suite_config(config)
    adapter.validate_single_config(suite_cfg)
    adapter.preflight_single(suite_cfg)

    warmup = bool(config.get("warmup", True))
    if warmup:
        adapter.warmup_single()

    rows: list[dict] = []
    case_summaries: list[dict] = []
    failed: list[str] = []
    for case_index, case in enumerate(suite_cfg["cases"]):
        case_rows: list[dict] = []
        for trial in range(case["repeats"]):
            row = _run_trial(adapter, run_id, case_index, case, trial, suite_cfg, tag)
            rows.append(row)
            case_rows.append(row)
            if not row["checks"]["passed"]:
                failed.append(f"{case['name']}/r{trial}")
        passed_count = sum(1 for row in case_rows if row["checks"]["passed"])
        case_summaries.append({
            "case": case["name"],
            "params": {
                "input_tokens": case["tokens"],
                "npredict": suite_cfg["npredict"],
                "repeats": case["repeats"],
                "streams": 1,
                "retrieval": suite_cfg["retrieval"],
            },
            "stats": _case_stats(case_rows),
            "checks": {"passed": passed_count, "total": len(case_rows)},
        })

    duration = time.monotonic() - t0
    engine_meta = build_engine_meta(config, adapter.single_engine_meta() or {})

    protocol = {
        "prompt_mode": suite_cfg["prompt_mode"],
        "no_cache": {
            "method": adapter.single_no_cache_method,
            "verified": bool(rows) and all(row.get("no_cache_verified") is True for row in rows),
        },
        "temperature": 0,
        "seed": 42,
        "npredict": suite_cfg["npredict"],
        "repeats": suite_cfg["repeats"],
        "warmup": warmup,
        "metric_source": dict(adapter.single_metric_source),
    }
    summary = {
        "schema": "llm-eval/v1",
        "run": {
            "id": run_id,
            "suite": "single",
            "tag": tag,
            "started_at": started_at,
            "duration_s": round(duration, 3),
            "engine": engine_meta,
            "env": {"host": runtime.hostname()},
        },
        "protocol": protocol,
        "cases": case_summaries,
        "checks": {"passed": len(failed) == 0, "failed": failed},
    }
    return summary, rows
