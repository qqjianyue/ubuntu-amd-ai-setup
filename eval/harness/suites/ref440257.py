"""ref440257 suite: ModelScope 440257 replicated workload (SPEC §6.3).

Fixed workload, independent of engine:
  * 3 short-text tasks (english_tech / code_hip / chinese_reasoning), thinking off;
  * 3 NIAH tiers (4K=3090 / 16K=12298 / 32K=24574 target tokens) with a verification
    code buried mid-document and expected at the start of the answer.

Prompts are encoded with the engine's own tokenizer + chat template (prompt_mode
text_exact) so the server evaluates exactly the intended token count. Assertions:
exact_input_pass + output_length_pass + retrieval_pass (short = non-empty answer,
NIAH = verification code present). Metrics/rows reuse the single-stream schema.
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
from .single import _case_stats, _fill_metrics


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_suite_config(config: dict) -> dict:
    node = (config.get("suites") or {}).get("ref440257")
    if not isinstance(node, dict):
        raise ValueError("suites.ref440257 is missing or not an object")
    npredict = node.get("npredict", 256)
    if not _is_int(npredict) or npredict < 1:
        raise ValueError(f"suites.ref440257.npredict must be a positive integer, got {npredict!r}")
    repeats = node.get("repeats", 2)
    if not _is_int(repeats) or repeats < 1:
        raise ValueError(f"suites.ref440257.repeats must be a positive integer, got {repeats!r}")
    max_context = (config.get("limits") or {}).get("max_context")
    if not _is_int(max_context) or max_context < 1:
        raise ValueError("limits.max_context must be a positive integer")
    niah = list(prompts.REF_NIAH)
    if not niah:
        raise ValueError("ref440257 NIAH tiers are empty")
    max_target = max(target for _, target in niah)
    needed = max_target + npredict
    if needed > max_context:
        raise ValueError(
            f"ref440257 NIAH max target + npredict ({max_target}+{npredict}={needed}) "
            f"exceeds limits.max_context ({max_context})"
        )
    return {"npredict": npredict, "repeats": repeats}


def _plan_cases() -> list[dict]:
    cases: list[dict] = []
    for task, _ in prompts.REF_SHORT:
        cases.append({
            "kind": "short",
            "name": task,
            "task": task,
            "label": None,
            "target": None,
        })
    for label, target in prompts.REF_NIAH:
        cases.append({
            "kind": "niah",
            "name": f"niah-{label}",
            "task": "niah",
            "label": label,
            "target": target,
        })
    return cases


def _base_row(run_id: str, case: dict, trial: int, npredict: int) -> dict:
    return {
        "kind": "request",
        "run_id": run_id,
        "suite": "ref440257",
        "case": case["name"],
        "trial": trial,
        "name": f"{case['name']}-r{trial}",
        "stream": 1,
        "input_tokens_target": case["target"],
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
            "retrieval_pass": False,
            "passed": False,
        },
        "error": None,
    }


def _evaluate_checks(facts, prepared, target: int, npredict: int, case: dict) -> dict:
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
    text = facts.text if isinstance(facts.text, str) else ""
    if case["kind"] == "short":
        retrieval_pass = bool(text.strip())
    else:
        code = prompts.niah_code(case["label"])
        retrieval_pass = bool(code in text)
    return {
        "exact_input_pass": exact_input,
        "output_length_pass": output_length,
        "retrieval_pass": retrieval_pass,
        "passed": bool(exact_input and output_length and retrieval_pass),
    }


def _failure_reason(checks: dict, facts, target: int, npredict: int, case: dict) -> str:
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
            f"output_length_pass failed (npredict={npredict}, predicted_n={facts.predicted_n}, "
            f"usage_completion_tokens={facts.usage_completion_tokens})"
        )
    if not checks["retrieval_pass"]:
        if case["kind"] == "short":
            reasons.append("retrieval_pass failed (empty completion content)")
        else:
            code = prompts.niah_code(case["label"])
            reasons.append(f"retrieval_pass failed (missing verification code {code})")
    return "; ".join(reasons)[:400]


def _run_trial(adapter, run_id: str, case: dict, trial: int,
               suite_cfg: dict, tag: str) -> dict:
    npredict = suite_cfg["npredict"]
    row = _base_row(run_id, case, trial, npredict)
    trial_tag = f"{tag}-{case['name']}-r{trial}"
    try:
        if case["kind"] == "short":
            text = prompts.ref_short_prompt(case["task"])
            prepared = adapter.prepare_text_prompt(text, npredict)
            target = prepared.prompt_tokens_sent
            if not _is_int(target) or target < 1:
                raise RuntimeError(f"invalid prepared prompt token count: {target!r}")
            row["input_tokens_target"] = target
        else:
            target = case["target"]
            code = prompts.niah_code(case["label"])

            def count(candidate: str) -> int:
                return adapter.count_text_tokens(candidate, npredict)

            text = prompts.build_niah_text(count, target, code, trial_tag)
            prepared = adapter.prepare_text_prompt(text, npredict, expected_tokens=target)
    except Exception as exc:  # noqa: BLE001 - record trial failure and continue
        row["error"] = f"prepare_prompt failed: {type(exc).__name__}: {exc}"[:400]
        return row

    sampler = ResourceSampler()
    sampler.start()
    facts = None
    exec_error = None
    try:
        facts = adapter.execute_ref_prompt(prepared, npredict)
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
    checks = _evaluate_checks(facts, prepared, target, npredict, case)
    row["checks"] = checks
    if not checks["passed"]:
        row["error"] = _failure_reason(checks, facts, target, npredict, case)
    return row


def _case_params(case: dict, case_rows: list[dict], npredict: int, repeats: int) -> dict:
    common = {
        "kind": case["kind"],
        "npredict": npredict,
        "repeats": repeats,
        "streams": 1,
        "retrieval": "nonempty" if case["kind"] == "short" else "code",
    }
    if case["kind"] == "short":
        input_tokens = next(
            (row["input_tokens_target"] for row in case_rows
             if row.get("input_tokens_target") is not None),
            None,
        )
        return {"task": case["task"], "input_tokens": input_tokens, **common}
    return {
        "label": case["label"],
        "input_tokens": case["target"],
        "expected_code": prompts.niah_code(case["label"]),
        **common,
    }


def run_ref440257(config: dict, run_id: str, tag: str) -> tuple[dict, list[dict]]:
    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    t0 = time.monotonic()
    endpoint = config["endpoint"]
    key, key_error = load_api_key(endpoint.get("api_key_file"))
    if key_error:
        raise RuntimeError(f"api key unavailable: {key_error}")
    client = HttpClient(endpoint["base_url"], api_key=key)
    adapter = create_adapter(config, client, key_error=None)
    suite_cfg = _parse_suite_config(config)
    adapter.validate_ref440257_config(suite_cfg)
    adapter.preflight_ref440257(suite_cfg)

    warmup = bool(config.get("warmup", True))
    if warmup:
        adapter.warmup_ref440257()

    rows: list[dict] = []
    case_summaries: list[dict] = []
    failed: list[str] = []
    for case in _plan_cases():
        case_rows: list[dict] = []
        for trial in range(suite_cfg["repeats"]):
            row = _run_trial(adapter, run_id, case, trial, suite_cfg, tag)
            rows.append(row)
            case_rows.append(row)
            if not row["checks"]["passed"]:
                failed.append(f"{case['name']}/r{trial}")
        passed_count = sum(1 for row in case_rows if row["checks"]["passed"])
        case_summaries.append({
            "case": case["name"],
            "params": _case_params(case, case_rows, suite_cfg["npredict"], suite_cfg["repeats"]),
            "stats": _case_stats(case_rows),
            "checks": {"passed": passed_count, "total": len(case_rows)},
        })

    duration = time.monotonic() - t0
    engine_meta = build_engine_meta(config, adapter.single_engine_meta() or {})

    protocol = {
        "prompt_mode": "text_exact",
        "no_cache": {
            "method": adapter.ref440257_no_cache_method,
            "verified": bool(rows) and all(row.get("no_cache_verified") is True for row in rows),
        },
        "temperature": 0,
        "seed": 42,
        "npredict": suite_cfg["npredict"],
        "repeats": suite_cfg["repeats"],
        "warmup": warmup,
        "metric_source": dict(adapter.ref440257_metric_source),
    }
    summary = {
        "schema": "llm-eval/v1",
        "run": {
            "id": run_id,
            "suite": "ref440257",
            "tag": tag,
            "started_at": started_at,
            "duration_s": round(duration, 3),
            "engine": engine_meta,
            "env": {"host": runtime.hostname()},
        },
        "protocol": protocol,
        "cases": case_summaries,
        "checks": {"passed": len(failed) == 0, "failed": failed},
        "reference": prompts.REF440257_REFERENCE,
    }
    return summary, rows
