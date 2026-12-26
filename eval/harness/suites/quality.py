"""quality suite: self-authored deterministic task bank (SPEC §6.7).

Fixed, engine-independent workload built from :mod:`quality`:
  * T1 instruction-constraint (20), T2 extraction (12), T3 math (16), T4 long-context (8).

Prompts are encoded with the engine's own tokenizer + chat template (prompt_mode
text_exact). Unlike ref440257/single, quality allows early EOS: the adapter sends
``ignore_eos=false`` so the model stops naturally, and ``output_length_pass`` only
requires ``1 <= predicted_n <= npredict``. Assertions: exact_input_pass (sent tokens
== evaluated tokens, no cache) + output_length_pass + retrieval_pass (task-level
deterministic grading). Per-check evidence is stored in each row's ``quality`` field;
no response text is persisted. Metrics/rows reuse the single-stream schema.
"""
from __future__ import annotations

from .. import runtime
import time
from datetime import datetime

from .. import prompts
from ..adapters import create_adapter
from ..apikey import load_api_key
from ..engine_config import build_engine_meta
from ..http_client import HttpClient
from ..quality import QUALITY_DATA_VERSION, TASKS, build_cases, grade_case
from ..quality import longctx as quality_longctx
from ..sampler import ResourceSampler
from .single import _case_stats, _fill_metrics

REFERENCE = ("Self-authored deterministic quality task bank "
             "(SPEC section 6.7 / eval/QUALITY-DESIGN.md; no external dataset, "
             "no LLM judge); data version " + QUALITY_DATA_VERSION)


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_suite_config(config: dict) -> dict:
    node = (config.get("suites") or {}).get("quality")
    if not isinstance(node, dict):
        raise ValueError("suites.quality is missing or not an object")
    repeats = node.get("repeats", 1)
    if not _is_int(repeats) or repeats < 1:
        raise ValueError(f"suites.quality.repeats must be a positive integer, got {repeats!r}")
    tasks = node.get("tasks")
    if tasks is not None:
        if not isinstance(tasks, list) or not tasks:
            raise ValueError("suites.quality.tasks must be a non-empty array")
        unknown = [name for name in tasks if name not in TASKS]
        if unknown:
            raise ValueError(f"suites.quality.tasks contains unknown task(s): {unknown}")
        if len(set(tasks)) != len(tasks):
            raise ValueError("suites.quality.tasks contains duplicate task(s)")
        tasks = list(tasks)
    max_context = (config.get("limits") or {}).get("max_context")
    if not _is_int(max_context) or max_context < 1:
        raise ValueError("limits.max_context must be a positive integer")
    selected = tasks if tasks else list(TASKS)
    if "longctx" in selected:
        tiers = list(quality_longctx.QUALITY_LONGCTX)
        if not tiers:
            raise ValueError("quality long-context tiers are empty")
        max_target = max(target for _, target in tiers)
        npredict = quality_longctx.NPREDICT["longctx"]
        needed = max_target + npredict
        if needed > max_context:
            raise ValueError(
                f"quality long-context max target + npredict ({max_target}+{npredict}={needed}) "
                f"exceeds limits.max_context ({max_context})"
            )
    return {"repeats": repeats, "tasks": tasks}


def _base_row(run_id: str, case: dict, trial: int) -> dict:
    return {
        "kind": "request",
        "run_id": run_id,
        "suite": "quality",
        "case": case["id"],
        "trial": trial,
        "name": f"{case['id']}-r{trial}",
        "stream": 1,
        "input_tokens_target": None,
        "prompt_tokens_sent": None,
        "prompt_n": None,
        "cache_n": None,
        "no_cache_verified": None,
        "predicted_n": None,
        "npredict": case["npredict"],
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
            "retrieval_pass": False,
            "passed": False,
        },
        "quality": None,
        "error": None,
    }


def _evaluate_checks(facts, target, case: dict, graded_rows: list) -> dict:
    npredict = case["npredict"]
    exact_input = bool(
        facts.prompt_tokens_sent == facts.prompt_n
        and (facts.usage_prompt_tokens is None or facts.usage_prompt_tokens == facts.prompt_n)
        and facts.no_cache_verified is True
    )
    if target is not None:
        exact_input = exact_input and facts.prompt_tokens_sent == target
    output_length = bool(
        _is_int(facts.predicted_n) and 1 <= facts.predicted_n <= npredict
        and (facts.usage_completion_tokens is None or facts.usage_completion_tokens == facts.predicted_n)
    )
    retrieval_pass = bool(graded_rows) and all(row["passed"] for row in graded_rows)
    return {
        "exact_input_pass": exact_input,
        "output_length_pass": output_length,
        "retrieval_pass": retrieval_pass,
        "passed": bool(exact_input and output_length and retrieval_pass),
    }


def _failure_reason(checks: dict, facts, target, case: dict, graded_rows: list) -> str:
    reasons: list[str] = []
    if not checks["exact_input_pass"]:
        reasons.append(
            f"exact_input_pass failed (target={target}, "
            f"prompt_tokens_sent={facts.prompt_tokens_sent}, prompt_n={facts.prompt_n}, "
            f"usage_prompt_tokens={facts.usage_prompt_tokens}, cache_n={facts.cache_n}, "
            f"no_cache_verified={facts.no_cache_verified})"
        )
    if not checks["output_length_pass"]:
        reasons.append(
            f"output_length_pass failed (npredict={case['npredict']}, "
            f"predicted_n={facts.predicted_n}, usage_completion_tokens={facts.usage_completion_tokens})"
        )
    if not checks["retrieval_pass"]:
        failed_checks = [row["id"] for row in graded_rows if not row["passed"]]
        reasons.append(f"retrieval_pass failed (failed checks: {', '.join(failed_checks) or 'none'})")
    return "; ".join(reasons)[:400]


def _run_trial(adapter, run_id: str, case: dict, case_index: int, trial: int,
               suite_cfg: dict, tag: str) -> dict:
    row = _base_row(run_id, case, trial)
    seed = prompts.trial_seed(case_index, trial) if case["seeded"] else 0
    trial_tag = f"{tag}-{case['id']}-r{trial}"
    is_longctx = case.get("kind") == "longctx"
    try:
        if is_longctx:
            target = case["target_tokens"]

            def count(candidate: str) -> int:
                return adapter.count_text_tokens(candidate, case["npredict"])

            made = case["make_longctx"](seed, count, trial_tag)
            prepared = adapter.prepare_text_prompt(
                made["prompt"], case["npredict"], expected_tokens=target)
        else:
            made = case["make"](seed)
            prepared = adapter.prepare_text_prompt(made["prompt"], case["npredict"])
            # Multi-seeded cases must vary the *sampling* seed, not only the
            # generated prompt: fixed-prompt families (word count) otherwise send
            # byte-identical requests on every repeat and the run measures engine
            # determinism instead of model variance.
            if case["seeded"]:
                prepared.seed = seed
            target = prepared.prompt_tokens_sent
            if not _is_int(target) or target < 1:
                raise RuntimeError(f"invalid prepared prompt token count: {target!r}")
        row["input_tokens_target"] = target
    except Exception as exc:  # noqa: BLE001 - record trial failure and continue
        row["error"] = f"prepare_prompt failed: {type(exc).__name__}: {exc}"[:400]
        return row

    sampler = ResourceSampler()
    sampler.start()
    facts = None
    exec_error = None
    try:
        facts = adapter.execute_quality_prompt(prepared, case["npredict"])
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
    text = facts.text if isinstance(facts.text, str) else ""
    graded_rows = grade_case(text, made["spec"])
    checks = _evaluate_checks(facts, target, case, graded_rows)
    row["checks"] = checks
    row["quality"] = {
        "task": case["task"],
        "family": case["family"],
        "seed": seed if case["seeded"] else None,
        "checks": graded_rows,
    }
    if not checks["passed"]:
        row["error"] = _failure_reason(checks, facts, target, case, graded_rows)
    return row


def _case_params(case: dict, case_rows: list[dict], repeats: int) -> dict:
    params = {
        "task": case["task"],
        "family": case["family"],
        "npredict": case["npredict"],
        "repeats": repeats,
        "streams": 1,
        "data_version": QUALITY_DATA_VERSION,
    }
    if case.get("kind") == "longctx":
        params["tier"] = case["tier"]
    if case.get("tolerance"):
        # Grading tolerance is part of the measurement definition, not a detail:
        # the same run without it is not comparable (see SPEC §6.7).
        params["tolerance"] = case["tolerance"]
    if case["seeded"]:
        params["seeded"] = True
    params["input_tokens"] = next(
        (row["input_tokens_target"] for row in case_rows
         if row.get("input_tokens_target") is not None),
        None,
    )
    return params


def run_quality(config: dict, run_id: str, tag: str) -> tuple[dict, list[dict]]:
    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    t0 = time.monotonic()
    endpoint = config["endpoint"]
    key, key_error = load_api_key(endpoint.get("api_key_file"))
    if key_error:
        raise RuntimeError(f"api key unavailable: {key_error}")
    client = HttpClient(endpoint["base_url"], api_key=key)
    adapter = create_adapter(config, client, key_error=None)
    suite_cfg = _parse_suite_config(config)
    adapter.validate_quality_config(suite_cfg)
    adapter.preflight_quality(suite_cfg)

    warmup = bool(config.get("warmup", True))
    if warmup:
        adapter.warmup_quality()

    cases = build_cases(suite_cfg["tasks"])
    rows: list[dict] = []
    case_summaries: list[dict] = []
    failed: list[str] = []
    for case_index, case in enumerate(cases):
        case_rows: list[dict] = []
        for trial in range(suite_cfg["repeats"]):
            row = _run_trial(adapter, run_id, case, case_index, trial, suite_cfg, tag)
            rows.append(row)
            case_rows.append(row)
            if not row["checks"]["passed"]:
                failed.append(f"{case['id']}/r{trial}")
        passed_count = sum(1 for row in case_rows if row["checks"]["passed"])
        case_summaries.append({
            "case": case["id"],
            "params": _case_params(case, case_rows, suite_cfg["repeats"]),
            "stats": _case_stats(case_rows),
            "checks": {"passed": passed_count, "total": len(case_rows)},
        })

    duration = time.monotonic() - t0
    engine_meta = build_engine_meta(config, adapter.single_engine_meta() or {})

    protocol = {
        "prompt_mode": "text_exact",
        "no_cache": {
            "method": adapter.quality_no_cache_method,
            "verified": bool(rows) and all(row.get("no_cache_verified") is True for row in rows),
        },
        "temperature": 0,
        "seed": 42,
        "repeats": suite_cfg["repeats"],
        "warmup": warmup,
        "metric_source": dict(adapter.quality_metric_source),
    }
    summary = {
        "schema": "llm-eval/v1",
        "run": {
            "id": run_id,
            "suite": "quality",
            "tag": tag,
            "started_at": started_at,
            "duration_s": round(duration, 3),
            "engine": engine_meta,
            "env": {"host": runtime.hostname()},
        },
        "protocol": protocol,
        "cases": case_summaries,
        "checks": {"passed": len(failed) == 0, "failed": failed},
        "reference": REFERENCE,
    }
    return summary, rows