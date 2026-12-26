"""spec_stats suite: speculative-decoding acceptance statistics (SPEC §6.5).

One round = the configured number of fixed text prompts executed serially (default 3
prompts x npredict=300, repeats=4). One result row per round aggregates that round's
completion tokens, wall clock and spec-decode counters; case stats aggregate the
per-round values as {median,min,max,mean,n}. Raw per-position acceptance rates stay
on the round row (``draft_pos_accept``).

Adapters only perform requests and extract raw facts; this suite owns assertions,
formulas (metrics.py), aggregation and result assembly.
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

CASE_NAME = "spec"
SPEC_STATS_FIELDS = metrics.STAT_FIELDS + ("draft_steps", "draft_n", "draft_n_accepted")


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_suite_config(config: dict) -> dict:
    node = (config.get("suites") or {}).get("spec_stats")
    if not isinstance(node, dict):
        raise ValueError("suites.spec_stats is missing or not an object")
    source = node.get("source", "metrics")
    if source not in ("metrics", "timings"):
        raise ValueError(f"suites.spec_stats.source must be 'metrics' or 'timings', got {source!r}")
    prompt_count = node.get("prompts", 3)
    if not _is_int(prompt_count) or prompt_count < 1:
        raise ValueError(
            f"suites.spec_stats.prompts must be a positive integer, got {prompt_count!r}"
        )
    if prompt_count > len(prompts.SPEC_PROMPTS):
        raise ValueError(
            f"suites.spec_stats.prompts must be <= {len(prompts.SPEC_PROMPTS)} "
            f"(fixed prompts), got {prompt_count}"
        )
    npredict = node.get("npredict", 300)
    if not _is_int(npredict) or npredict < 1:
        raise ValueError(f"suites.spec_stats.npredict must be a positive integer, got {npredict!r}")
    repeats = node.get("repeats", 4)
    if not _is_int(repeats) or repeats < 1:
        raise ValueError(f"suites.spec_stats.repeats must be a positive integer, got {repeats!r}")
    max_context = (config.get("limits") or {}).get("max_context")
    if not _is_int(max_context) or max_context < 1:
        raise ValueError("limits.max_context must be a positive integer")
    if npredict >= max_context:
        raise ValueError(
            f"spec_stats npredict ({npredict}) must be smaller than limits.max_context "
            f"({max_context}) so the fixed prompt still fits"
        )
    return {
        "source": source,
        "prompts": prompt_count,
        "npredict": npredict,
        "repeats": repeats,
    }


def _base_row(run_id: str, trial: int, total_npredict: int) -> dict:
    return {
        "kind": "request",
        "run_id": run_id,
        "suite": "spec_stats",
        "case": CASE_NAME,
        "trial": trial,
        "name": f"{CASE_NAME}-r{trial}",
        "stream": 1,
        "input_tokens_target": None,
        "prompt_tokens_sent": None,
        "prompt_n": None,
        "cache_n": None,
        "no_cache_verified": None,
        "predicted_n": None,
        "npredict": total_npredict,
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
        "draft_steps": None,
        "draft_accept_rate": None,
        "mean_accept_len": None,
        "true_decode_steps": None,
        "draft_pos_accept": None,
        "vram_before_bytes": None,
        "vram_peak_bytes": None,
        "vram_total_bytes": None,
        "vram_cards": None,
        "mem_available_before_bytes": None,
        "mem_available_min_bytes": None,
        "checks": {
            "exact_input_pass": False,
            "output_length_pass": False,
            "retrieval_pass": True,
            "passed": False,
        },
        "error": None,
    }


def _sum_if_all(values):
    if any(value is None for value in values):
        return None
    return sum(values)


def _fill_round_row(row: dict, facts_list: list, row_wall: float) -> None:
    prompt_tokens = _sum_if_all([f.prompt_n for f in facts_list])
    predicted = _sum_if_all([f.predicted_n for f in facts_list])
    prefill_ms = _sum_if_all([f.prefill_ms for f in facts_list])
    decode_ms = _sum_if_all([f.decode_ms for f in facts_list])
    draft_n = _sum_if_all([f.draft_n for f in facts_list])
    accepted = _sum_if_all([f.draft_n_accepted for f in facts_list])
    draft_steps = _sum_if_all([f.draft_steps for f in facts_list])
    cache_n = _sum_if_all([f.cache_n for f in facts_list])
    no_cache_verified = bool(facts_list) and all(f.no_cache_verified is True for f in facts_list)
    client_walls = [f.client_wall_s for f in facts_list]
    wall = _sum_if_all(client_walls)
    if wall is None or wall <= 0:
        wall = row_wall

    row["prompt_n"] = prompt_tokens
    row["cache_n"] = cache_n
    row["no_cache_verified"] = no_cache_verified
    row["predicted_n"] = predicted
    row["prefill_ms"] = metrics.round_ms(prefill_ms)
    row["decode_ms"] = metrics.round_ms(decode_ms)
    row["prefill_tok_s"] = metrics.round_metric(
        "prefill_tok_s", metrics.prefill_tok_s(prompt_tokens, prefill_ms)
    )
    row["decode_tok_s"] = metrics.round_metric(
        "decode_tok_s", metrics.decode_tok_s(predicted, decode_ms)
    )
    row["true_decode_steps"] = metrics.true_decode_steps(predicted, accepted)
    row["decode_step_tok_s"] = metrics.round_metric(
        "decode_step_tok_s", metrics.decode_step_tok_s(predicted, accepted, decode_ms)
    )
    row["e2e_tok_s"] = metrics.round_metric("e2e_tok_s", metrics.e2e_tok_s(predicted, wall))
    row["client_wall_s"] = round(wall, 3)
    row["draft_n"] = draft_n
    row["draft_n_accepted"] = accepted
    row["draft_steps"] = draft_steps
    row["draft_accept_rate"] = metrics.round_metric(
        "draft_accept_rate", metrics.draft_accept_rate(accepted, draft_n)
    )
    row["mean_accept_len"] = metrics.round_metric(
        "mean_accept_len", metrics.mean_accept_len(predicted, accepted, draft_steps)
    )

    pos_dicts = [f.extra.get("pos_accepted") for f in facts_list]
    if draft_steps and all(isinstance(item, dict) for item in pos_dicts):
        positions = sorted({pos for item in pos_dicts for pos in item})
        rates = []
        for pos in positions:
            count = sum(max(int(item.get(pos, 0)), 0) for item in pos_dicts)
            rate = metrics.draft_accept_rate(count, draft_steps)
            rates.append(metrics.round_metric("draft_accept_rate", rate) if rate is not None else None)
        row["draft_pos_accept"] = rates

    total_npredict = row["npredict"]
    exact_input = bool(no_cache_verified and prompt_tokens is not None)
    output_length = bool(predicted is not None and predicted == total_npredict)
    checks = {
        "exact_input_pass": exact_input,
        "output_length_pass": output_length,
        "retrieval_pass": True,
        "passed": bool(exact_input and output_length),
    }
    row["checks"] = checks
    if not checks["passed"]:
        reasons = []
        if not exact_input:
            reasons.append(
                "exact_input_pass failed (no-cache verification incomplete: "
                f"no_cache_verified={row['no_cache_verified']}, cache_n={row['cache_n']}, "
                f"prompt_n={row['prompt_n']})"
            )
        if not output_length:
            reasons.append(
                f"output_length_pass failed (expected {total_npredict} total completion tokens, "
                f"got {predicted})"
            )
        row["error"] = "; ".join(reasons)[:400]


def _run_round(adapter, run_id: str, round_index: int, prompt_texts: list[str],
               npredict: int) -> dict:
    total_npredict = len(prompt_texts) * npredict
    row = _base_row(run_id, round_index, total_npredict)
    sampler = ResourceSampler()
    sampler.start()
    t0 = time.monotonic()
    facts_list: list = []
    error = None
    try:
        for prompt_index, prompt_text in enumerate(prompt_texts):
            try:
                facts_list.append(adapter.execute_spec_prompt(prompt_text, npredict))
            except Exception as exc:  # noqa: BLE001 - record round failure and continue
                error = f"prompt[{prompt_index}]: {type(exc).__name__}: {exc}"
                break
    finally:
        row_wall = time.monotonic() - t0
        sampler.stop()
    row["vram_before_bytes"] = sampler.vram_before_bytes()
    row["vram_peak_bytes"] = sampler.vram_peak_bytes()
    row["vram_total_bytes"] = sampler.vram_total_bytes()
    row["vram_cards"] = sampler.vram_cards_summary()
    row["mem_available_before_bytes"] = sampler.mem_available_before_bytes()
    row["mem_available_min_bytes"] = sampler.mem_available_min_bytes()
    if error is not None:
        row["error"] = error[:400]
        return row
    _fill_round_row(row, facts_list, row_wall)
    return row


def _case_stats(case_rows: list[dict]) -> dict:
    passed_rows = [row for row in case_rows if row["checks"]["passed"]]
    stats: dict = {}
    for field in SPEC_STATS_FIELDS:
        values = metrics.collect_stat_values(passed_rows, field)
        if values:
            stats[field] = metrics.aggregate(values, metrics.METRIC_DIGITS[field])
    return stats


def run_spec_stats(config: dict, run_id: str, tag: str) -> tuple[dict, list[dict]]:
    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    t0 = time.monotonic()
    endpoint = config["endpoint"]
    key, key_error = load_api_key(endpoint.get("api_key_file"))
    if key_error:
        raise RuntimeError(f"api key unavailable: {key_error}")
    client = HttpClient(endpoint["base_url"], api_key=key)
    adapter = create_adapter(config, client, key_error=None)
    suite_cfg = _parse_suite_config(config)
    adapter.validate_spec_stats_config(suite_cfg)
    adapter.preflight_spec_stats(suite_cfg)

    warmup = bool(config.get("warmup", True))
    if warmup:
        adapter.warmup_spec_stats()

    prompt_texts = prompts.spec_prompts(suite_cfg["prompts"])
    rows: list[dict] = []
    failed: list[str] = []
    for round_index in range(suite_cfg["repeats"]):
        row = _run_round(adapter, run_id, round_index, prompt_texts, suite_cfg["npredict"])
        rows.append(row)
        if not row["checks"]["passed"]:
            failed.append(f"{CASE_NAME}/r{round_index}")

    passed_count = sum(1 for row in rows if row["checks"]["passed"])
    duration = time.monotonic() - t0
    engine_meta = build_engine_meta(config, adapter.single_engine_meta() or {})
    protocol = {
        "prompt_mode": "none",
        "no_cache": {
            "method": adapter.spec_no_cache_method,
            "verified": bool(rows) and all(row.get("no_cache_verified") is True for row in rows),
        },
        "temperature": 0,
        "seed": 42,
        "npredict": suite_cfg["npredict"],
        "repeats": suite_cfg["repeats"],
        "warmup": warmup,
        "metric_source": dict(adapter.spec_metric_source),
    }
    summary = {
        "schema": "llm-eval/v1",
        "run": {
            "id": run_id,
            "suite": "spec_stats",
            "tag": tag,
            "started_at": started_at,
            "duration_s": round(duration, 3),
            "engine": engine_meta,
            "env": {"host": runtime.hostname()},
        },
        "protocol": protocol,
        "cases": [
            {
                "case": CASE_NAME,
                "params": {
                    "prompts": suite_cfg["prompts"],
                    "npredict": suite_cfg["npredict"],
                    "repeats": suite_cfg["repeats"],
                    "source": suite_cfg["source"],
                },
                "stats": _case_stats(rows),
                "checks": {"passed": passed_count, "total": len(rows)},
            }
        ],
        "checks": {"passed": len(failed) == 0, "failed": failed},
    }
    return summary, rows
