"""concurrency suite: N simultaneous streams per batch (SPEC §6.4).

Each batch fires N streaming requests at the same instant (threading.Barrier). Every
stream has a distinct input (unique seed per stream) and uses the adapter's no-cache
controls. Avalon (llamacpp) reports server timings per stream; vLLM reports
client-side metrics only (no /metrics polling during concurrent batches). Strata does
not declare concurrency capability (eval.json enabled=false).
"""
from __future__ import annotations

from .. import runtime
import threading
import time
from datetime import datetime

from .. import metrics, prompts
from ..adapters import create_adapter
from ..adapters.base import SINGLE_TIMEOUT
from ..apikey import load_api_key
from ..engine_config import build_engine_meta
from ..http_client import HttpClient
from ..sampler import ResourceSampler


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _resolve_target(prompt_tokens: int) -> int:
    return prompts.SHORT_PROMPT_TOKENS if prompt_tokens == 0 else prompt_tokens


def _parse_roles(node: dict, npredict: int, repeats: int, max_context: int) -> list[dict]:
    raw_roles = node.get("roles")
    if not isinstance(raw_roles, list) or not raw_roles:
        raise ValueError("suites.concurrency.roles must be a non-empty list")
    seen: set[str] = set()
    roles: list[dict] = []
    streams: list[dict] = []
    for item in raw_roles:
        if not isinstance(item, dict):
            raise ValueError("suites.concurrency.roles entries must be objects")
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"concurrency role name must be a non-empty string: {name!r}")
        if name in seen:
            raise ValueError(f"duplicate suites.concurrency role name: {name!r}")
        seen.add(name)
        raw_tokens = item.get("prompt_tokens")
        if not _is_int(raw_tokens) or raw_tokens < 0:
            raise ValueError(f"concurrency role {name!r} prompt_tokens must be an integer >= 0")
        role_npredict = item.get("npredict", npredict)
        if not _is_int(role_npredict) or role_npredict < 1:
            raise ValueError(f"concurrency role {name!r} npredict must be a positive integer")
        count = item.get("count")
        if not _is_int(count) or count < 1:
            raise ValueError(f"concurrency role {name!r} count must be a positive integer")
        target = _resolve_target(raw_tokens)
        if target + role_npredict > max_context:
            raise ValueError(
                f"concurrency role {name!r} prompt_tokens+npredict ({target}+{role_npredict}) "
                f"exceeds limits.max_context ({max_context})"
            )
        roles.append({
            "name": name,
            "prompt_tokens": target,
            "npredict": role_npredict,
            "count": count,
        })
        for k in range(count):
            label = f"{name}{k + 1}" if count > 1 else name
            streams.append({
                "label": label,
                "role": name,
                "tokens": target,
                "npredict": role_npredict,
            })
    name = "roles-" + "+".join(f"{r['name']}x{r['count']}" for r in roles)
    return [{
        "name": name,
        "level": None,
        "streams": streams,
        "repeats": repeats,
        "params": {
            "streams": len(streams),
            "prompt_tokens": [s["tokens"] for s in streams],
            "npredict": npredict,
            "repeats": repeats,
            "roles": roles,
        },
    }]


def _parse_suite_config(config: dict) -> dict:
    node = (config.get("suites") or {}).get("concurrency")
    if not isinstance(node, dict):
        raise ValueError("suites.concurrency is missing or not an object")
    prompt_mode = node.get("prompt_mode", "token_ids")
    if prompt_mode != "token_ids":
        raise ValueError(
            f"suites.concurrency.prompt_mode must be 'token_ids', got {prompt_mode!r}"
        )
    npredict = node.get("npredict", 256)
    if not _is_int(npredict) or npredict < 1:
        raise ValueError(f"suites.concurrency.npredict must be a positive integer, got {npredict!r}")
    repeats = node.get("repeats", 1)
    if not _is_int(repeats) or repeats < 1:
        raise ValueError(f"suites.concurrency.repeats must be a positive integer, got {repeats!r}")
    limits = config.get("limits") or {}
    max_context = limits.get("max_context")
    if not _is_int(max_context) or max_context < 1:
        raise ValueError("limits.max_context must be a positive integer")
    max_streams = limits.get("max_streams")
    if not _is_int(max_streams) or max_streams < 1:
        raise ValueError("limits.max_streams must be a positive integer")

    if node.get("roles") is not None:
        cases = _parse_roles(node, npredict, repeats, max_context)
    else:
        levels = node.get("levels")
        if not isinstance(levels, list) or not levels:
            raise ValueError("suites.concurrency.levels must be a non-empty list")
        seen_levels: set[int] = set()
        for level in levels:
            if not _is_int(level) or level < 1:
                raise ValueError(
                    f"suites.concurrency.levels entries must be positive integers, got {level!r}"
                )
            if level in seen_levels:
                raise ValueError(f"duplicate suites.concurrency level: {level}")
            seen_levels.add(level)
        raw_prompt_tokens = node.get("prompt_tokens", [0])
        if not isinstance(raw_prompt_tokens, list) or not raw_prompt_tokens:
            raise ValueError("suites.concurrency.prompt_tokens must be a non-empty list")
        seen_pt: set[int] = set()
        for pt in raw_prompt_tokens:
            if not _is_int(pt) or pt < 0:
                raise ValueError(
                    f"suites.concurrency.prompt_tokens entries must be integers >= 0, got {pt!r}"
                )
            if pt in seen_pt:
                raise ValueError(f"duplicate suites.concurrency prompt_tokens entry: {pt}")
            seen_pt.add(pt)
        cases = []
        for level in levels:
            for pt in raw_prompt_tokens:
                target = _resolve_target(pt)
                if target + npredict > max_context:
                    raise ValueError(
                        f"concurrency case N{level} prompt_tokens+npredict "
                        f"({target}+{npredict}) exceeds limits.max_context ({max_context})"
                    )
                suffix = "short" if pt == 0 else f"p{pt}"
                name = f"N{level}-{suffix}"
                streams = [
                    {"label": f"s{i + 1}", "role": None, "tokens": target, "npredict": npredict}
                    for i in range(level)
                ]
                cases.append({
                    "name": name,
                    "level": level,
                    "streams": streams,
                    "repeats": repeats,
                    "params": {
                        "streams": level,
                        "level": level,
                        "prompt_tokens": [target] * level,
                        "npredict": npredict,
                        "repeats": repeats,
                    },
                })
    for case in cases:
        if len(case["streams"]) > max_streams:
            raise ValueError(
                f"concurrency case {case['name']!r} needs {len(case['streams'])} streams, "
                f"exceeds limits.max_streams ({max_streams})"
            )
    return {
        "prompt_mode": prompt_mode,
        "npredict": npredict,
        "repeats": repeats,
        "max_streams": max_streams,
        "cases": cases,
    }


def _base_request_row(run_id: str, case: dict, trial: int, stream_index: int,
                      stream: dict) -> dict:
    label = stream["label"]
    return {
        "kind": "request",
        "run_id": run_id,
        "suite": "concurrency",
        "case": case["name"],
        "trial": trial,
        "name": f"{case['name']}-r{trial}-{label}",
        "role": stream["role"],
        "stream": stream_index + 1,
        "input_tokens_target": stream["tokens"],
        "prompt_tokens_sent": None,
        "prompt_n": None,
        "cache_n": None,
        "no_cache_verified": None,
        "predicted_n": None,
        "npredict": stream["npredict"],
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
            "retrieval_pass": True,
            "passed": False,
        },
        "error": None,
    }


def _evaluate_checks(facts, prepared, target: int, npredict: int) -> dict:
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
    return {
        "exact_input_pass": exact_input,
        "output_length_pass": output_length,
        "retrieval_pass": True,
        "passed": bool(exact_input and output_length),
    }


def _failure_reason(checks: dict, facts, target: int, npredict: int) -> str:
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


def _batch_summary_row(run_id: str, case: dict, trial: int, wall_s: float,
                       rows: list[dict], streams: list[dict], facts_list: list) -> dict:
    n_streams = len(streams)
    prompt_total = 0
    predicted_total = 0
    for row in rows:
        if _is_int(row.get("prompt_n")):
            prompt_total += row["prompt_n"]
        elif _is_int(row.get("prompt_tokens_sent")):
            prompt_total += row["prompt_tokens_sent"]
        if _is_int(row.get("predicted_n")):
            predicted_total += row["predicted_n"]
    wall = round(max(float(wall_s), 0.0), 3)
    if wall > 0:
        aggregate = round(predicted_total / wall, 1)
        per_stream = round((predicted_total / wall) / n_streams, 1)
        aggregate_prefill = round(prompt_total / wall, 1)
    else:
        aggregate = 0.0
        per_stream = 0.0
        aggregate_prefill = None
    latencies = [
        row["client_wall_s"] for row in rows
        if isinstance(row.get("client_wall_s"), (int, float))
        and not isinstance(row["client_wall_s"], bool)
    ]
    latency_mean = round(sum(latencies) / len(latencies), 3) if latencies else None
    latency_max = round(max(latencies), 3) if latencies else None
    passed_streams = sum(1 for row in rows if row["checks"]["passed"])
    ok = f"{passed_streams}/{n_streams}"
    error = None
    if passed_streams != n_streams:
        parts = []
        for row, stream in zip(rows, streams):
            if not row["checks"]["passed"]:
                parts.append(f"{stream['label']}: {row['error'] or 'failed'}")
        error = ("; ".join(parts))[:400]
    slot_ids = [
        (facts.extra.get("slot_id") if facts is not None else None)
        for facts in facts_list
    ]
    if all(value is None for value in slot_ids):
        slot_ids = None
    return {
        "kind": "batch-summary",
        "run_id": run_id,
        "suite": "concurrency",
        "case": case["name"],
        "trial": trial,
        "streams": n_streams,
        "wall_s": wall,
        "prompt_tokens_total": prompt_total,
        "predicted_total": predicted_total,
        "aggregate_tok_s": aggregate,
        "per_stream_tok_s": per_stream,
        "aggregate_prefill_tok_s": aggregate_prefill,
        "latency_mean_s": latency_mean,
        "latency_max_s": latency_max,
        "ok": ok,
        "slot_ids": slot_ids,
        "error": error,
    }


def _run_batch(adapter, run_id: str, case_index: int, case: dict, trial: int,
               tag: str) -> tuple[list[dict], dict, bool]:
    streams = case["streams"]
    n_streams = len(streams)
    rows = [
        _base_request_row(run_id, case, trial, idx, stream)
        for idx, stream in enumerate(streams)
    ]

    # Build all prompts on the main thread before starting workers so a preparation
    # failure can never strand other threads at the barrier.
    prepared_list: list = [None] * n_streams
    prepare_errors: list[str | None] = [None] * n_streams
    for idx, stream in enumerate(streams):
        seed = prompts.concurrency_seed(case_index, trial, idx)
        stream_tag = f"{tag}-{case['name']}-r{trial}-{stream['label']}"
        try:
            prepared_list[idx] = adapter.prepare_concurrency_prompt(
                stream["tokens"], idx, stream_tag, seed, stream["npredict"]
            )
        except Exception as exc:  # noqa: BLE001 - record batch failure and continue
            prepare_errors[idx] = f"prepare_prompt failed: {type(exc).__name__}: {exc}"
    if any(err is not None for err in prepare_errors):
        first_bad = next(idx for idx, err in enumerate(prepare_errors) if err is not None)
        bad_label = streams[first_bad]["label"]
        for idx, row in enumerate(rows):
            if prepare_errors[idx] is not None:
                row["error"] = prepare_errors[idx][:400]
            else:
                row["error"] = f"batch aborted: prepare_prompt failed for stream {bad_label}"
        batch_row = _batch_summary_row(
            run_id, case, trial, 0.0, rows, streams, [None] * n_streams
        )
        return rows, batch_row, False

    batch_start: list[float | None] = [None]

    def _mark_start() -> None:
        batch_start[0] = time.monotonic()

    barrier = threading.Barrier(n_streams, action=_mark_start)
    facts_list: list = [None] * n_streams
    exec_errors: list[str | None] = [None] * n_streams
    end_times: list[float | None] = [None] * n_streams

    def worker(idx: int) -> None:
        stream = streams[idx]
        try:
            barrier.wait(timeout=SINGLE_TIMEOUT)
        except threading.BrokenBarrierError as exc:
            exec_errors[idx] = f"barrier failed: {type(exc).__name__}: {exc}"
            end_times[idx] = time.monotonic()
            return
        try:
            facts_list[idx] = adapter.execute_concurrency_stream(
                prepared_list[idx], stream["npredict"], timeout=SINGLE_TIMEOUT
            )
        except Exception as exc:  # noqa: BLE001 - record stream failure and continue
            exec_errors[idx] = f"{type(exc).__name__}: {exc}"
        finally:
            end_times[idx] = time.monotonic()

    sampler = ResourceSampler()
    sampler.start()
    threads = [
        threading.Thread(target=worker, args=(idx,), daemon=True)
        for idx in range(n_streams)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    sampler.stop()
    finished = time.monotonic()
    start_time = batch_start[0] if batch_start[0] is not None else finished
    end_time = max((t for t in end_times if t is not None), default=finished)
    wall_s = max(end_time - start_time, 0.0)

    vram_before = sampler.vram_before_bytes()
    vram_peak = sampler.vram_peak_bytes()
    vram_total = sampler.vram_total_bytes()
    vram_cards = sampler.vram_cards_summary()
    mem_before = sampler.mem_available_before_bytes()
    mem_min = sampler.mem_available_min_bytes()
    for idx, row in enumerate(rows):
        stream = streams[idx]
        prepared = prepared_list[idx]
        row["vram_before_bytes"] = vram_before
        row["vram_peak_bytes"] = vram_peak
        row["vram_total_bytes"] = vram_total
        row["vram_cards"] = (
            {name: dict(entry) for name, entry in vram_cards.items()} if vram_cards else None
        )
        row["mem_available_before_bytes"] = mem_before
        row["mem_available_min_bytes"] = mem_min
        row["prompt_tokens_sent"] = prepared.prompt_tokens_sent
        facts = facts_list[idx]
        error = exec_errors[idx]
        if error is not None or facts is None:
            row["error"] = (error or "no facts returned")[:400]
            continue
        _fill_metrics(row, facts)
        checks = _evaluate_checks(facts, prepared, stream["tokens"], stream["npredict"])
        row["checks"] = checks
        if not checks["passed"]:
            row["error"] = _failure_reason(checks, facts, stream["tokens"], stream["npredict"])

    batch_row = _batch_summary_row(run_id, case, trial, wall_s, rows, streams, facts_list)
    passed = all(row["checks"]["passed"] for row in rows)
    return rows, batch_row, passed


def _stream_stats(passed_rows: list[dict]) -> dict:
    stats: dict = {}
    for field in metrics.STAT_FIELDS:
        values = metrics.collect_stat_values(passed_rows, field)
        if values:
            stats[field] = metrics.aggregate(values, metrics.METRIC_DIGITS[field])
    return stats


def _case_stats(passed_request_rows: list[dict], passed_batch_rows: list[dict]) -> dict:
    stats: dict = {}
    for field in metrics.CONCURRENCY_BATCH_FIELDS:
        values = [
            row[field] for row in passed_batch_rows
            if row.get(field) is not None
            and isinstance(row[field], (int, float))
            and not isinstance(row[field], bool)
        ]
        if values:
            stats[field] = metrics.aggregate(values, metrics.METRIC_DIGITS[field])
    stats.update(_stream_stats(passed_request_rows))
    return stats


def run_concurrency(config: dict, run_id: str, tag: str) -> tuple[dict, list[dict]]:
    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    t0 = time.monotonic()
    endpoint = config["endpoint"]
    key, key_error = load_api_key(endpoint.get("api_key_file"))
    if key_error:
        raise RuntimeError(f"api key unavailable: {key_error}")
    client = HttpClient(endpoint["base_url"], api_key=key)
    adapter = create_adapter(config, client, key_error=None)
    raw_node = (config.get("suites") or {}).get("concurrency")
    if not isinstance(raw_node, dict):
        raise ValueError("suites.concurrency is missing or not an object")
    # Capability check runs before config/limit validation so unsupported engines
    # (Strata) always report the adapter limitation, not a level/limit error.
    adapter.validate_concurrency_config(raw_node)
    suite_cfg = _parse_suite_config(config)
    cap_info = adapter.preflight_concurrency(suite_cfg)
    runtime_cap = cap_info.get("max_streams") if isinstance(cap_info, dict) else None
    if not _is_int(runtime_cap) or runtime_cap < 1:
        raise RuntimeError(
            f"adapter {adapter.name} returned invalid concurrency cap: {runtime_cap!r}"
        )
    for case in suite_cfg["cases"]:
        if len(case["streams"]) > runtime_cap:
            raise RuntimeError(
                f"concurrency case {case['name']!r} needs {len(case['streams'])} streams, "
                f"exceeds runtime concurrency cap ({runtime_cap})"
            )

    warmup = bool(config.get("warmup", True))
    if warmup:
        adapter.warmup_concurrency()

    rows: list[dict] = []
    case_summaries: list[dict] = []
    failed: list[str] = []
    for case_index, case in enumerate(suite_cfg["cases"]):
        batches: list[dict] = []
        for trial in range(case["repeats"]):
            request_rows, batch_row, passed = _run_batch(
                adapter, run_id, case_index, case, trial, tag
            )
            rows.extend(request_rows)
            rows.append(batch_row)
            batches.append({"requests": request_rows, "batch": batch_row, "passed": passed})
            if not passed:
                failed.append(f"{case['name']}/r{trial}")
        passed_requests = [r for b in batches if b["passed"] for r in b["requests"]]
        passed_batches = [b["batch"] for b in batches if b["passed"]]
        case_summaries.append({
            "case": case["name"],
            "params": case["params"],
            "stats": _case_stats(passed_requests, passed_batches),
            "checks": {
                "passed": sum(1 for b in batches if b["passed"]),
                "total": len(batches),
            },
        })

    duration = time.monotonic() - t0
    engine_meta = build_engine_meta(config, adapter.single_engine_meta() or {})
    request_rows_all = [row for row in rows if row["kind"] == "request"]
    protocol = {
        "prompt_mode": suite_cfg["prompt_mode"],
        "no_cache": {
            "method": adapter.concurrency_no_cache_method,
            "verified": bool(request_rows_all)
            and all(row.get("no_cache_verified") is True for row in request_rows_all),
        },
        "temperature": 0,
        "seed": 42,
        "npredict": suite_cfg["npredict"],
        "repeats": suite_cfg["repeats"],
        "warmup": warmup,
        "metric_source": dict(adapter.concurrency_metric_source),
    }
    summary = {
        "schema": "llm-eval/v1",
        "run": {
            "id": run_id,
            "suite": "concurrency",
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
