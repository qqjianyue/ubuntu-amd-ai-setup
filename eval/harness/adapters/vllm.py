"""vLLM adapter: OpenAI chat with enable_thinking=false, plus /health_generate, /version,
/tokenize+/detokenize roundtrip and /metrics probes. Single-stream uses /v1/completions
(token ids + unique cache_salt) with per-trial /metrics deltas for prefill/decode timing.
"""
from __future__ import annotations

import json
import secrets
import time

from .. import prompts
from ..metrics import parse_prometheus, parse_prometheus_labelled, prometheus_positions
from .conformance import CONFORMANCE_CHECKS, ConformanceMixin
from .base import (
    BaseAdapter,
    CheckOutcome,
    GEN_TIMEOUT,
    SINGLE_TIMEOUT,
    SIMPLE_TIMEOUT,
    PreparedPrompt,
    SingleFacts,
    _is_int,
    fail,
    ok,
    snippet,
)

TOKENIZE_TEXT = "Hello, evaluation harness."
WARMUP_PROMPT_TOKENS = 32
WARMUP_NPREDICT = 16

PREFILL_COUNT = "vllm:request_prefill_time_seconds_count"
PREFILL_SUM = "vllm:request_prefill_time_seconds_sum"
DECODE_COUNT = "vllm:request_decode_time_seconds_count"
DECODE_SUM = "vllm:request_decode_time_seconds_sum"
PREFILL_KV_SUM = "vllm:request_prefill_kv_computed_tokens_sum"
# Canonical spec-decode counters -> accepted aliases (versions differ in _total suffix).
SPEC_METRIC_ALIASES = {
    "drafts": ("vllm:spec_decode_num_drafts_total", "vllm:spec_decode_num_drafts"),
    "draft_tokens": (
        "vllm:spec_decode_num_draft_tokens_total",
        "vllm:spec_decode_num_draft_tokens",
    ),
    "accepted": (
        "vllm:spec_decode_num_accepted_tokens_total",
        "vllm:spec_decode_num_accepted_tokens",
    ),
    "accepted_per_pos": (
        "vllm:spec_decode_num_accepted_tokens_per_pos_total",
        "vllm:spec_decode_num_accepted_tokens_per_pos",
    ),
}
SPEC_REQUIRED_KEYS = ("drafts", "draft_tokens", "accepted")
SPEC_COUNTER_KEYS = ("drafts", "draft_tokens", "accepted", "accepted_per_pos")
SPEC_INVARIANT_TOLERANCE = 2  # predicted_n - accepted - drafts in [-2, 2] (首 token/末步截断)


class VllmAdapter(ConformanceMixin, BaseAdapter):
    name = "vllm"
    default_checks = (
        "health", "auth", "models", "chat", "chat_stream",
        "health_generate", "version", "tokenize_roundtrip", "metrics",
    )
    conformance_checks = CONFORMANCE_CHECKS

    single_prompt_modes = ("token_ids",)
    single_retrieval_modes = ("none",)
    single_no_cache_method = "cache_salt+random_token_ids"
    single_metric_source = {
        "prefill_tok_s": "metrics",
        "decode_tok_s": "metrics",
        "decode_step_tok_s": "derived",
        "e2e_tok_s": "client",
        "ttft_s": "client",
        "client_wall_s": "client",
        "draft_accept_rate": "metrics",
        "mean_accept_len": "metrics",
    }

    # ref440257 suite (SPEC §6.3): text encoded with /tokenize (chat template, thinking off),
    # then sent as exact token ids to /v1/completions (same metrics/cache_salt path as single)
    ref440257_prompt_modes = ("text_exact",)
    ref440257_no_cache_method = "cache_salt+tokenize_chat_text"
    ref440257_metric_source = single_metric_source

    # quality suite (SPEC §6.7): same text_exact encoding, early EOS allowed
    quality_prompt_modes = ("text_exact",)
    quality_no_cache_method = "cache_salt+tokenize_chat_text"
    quality_metric_source = single_metric_source

    # concurrency suite (SPEC §6.4): streaming /v1/completions, per-stream cache_salt,
    # client-side metrics only (batch concurrency makes per-request /metrics deltas unusable)
    concurrency_prompt_modes = ("token_ids",)
    concurrency_no_cache_method = "cache_salt+random_token_ids"
    concurrency_metric_source = {
        "e2e_tok_s": "client",
        "ttft_s": "client",
        "client_wall_s": "client",
        "aggregate_tok_s": "client",
        "aggregate_prefill_tok_s": "client",
        "per_stream_tok_s": "derived",
        "latency_mean_s": "client",
        "latency_max_s": "client",
    }

    # spec_stats suite (SPEC §6.5): fixed text prompts, /metrics deltas
    spec_stats_sources = ("metrics",)
    spec_no_cache_method = "cache_salt+fixed_text_prompts"
    spec_metric_source = {
        "prefill_tok_s": "metrics",
        "decode_tok_s": "metrics",
        "decode_step_tok_s": "derived",
        "e2e_tok_s": "client",
        "ttft_s": "client",
        "client_wall_s": "client",
        "draft_accept_rate": "metrics",
        "mean_accept_len": "metrics",
    }

    def __init__(self, config: dict, client, key_error: str | None = None):
        super().__init__(config, client, key_error=key_error)
        self.runtime_version: str | None = None
        self._spec_names: dict = {key: None for key in SPEC_COUNTER_KEYS}
        self._spec_unavailable_reason: str | None = "spec_decode counters not probed yet"
        self._runtime_probed = False
        self._last_tokenize: tuple[str, list[int]] | None = None

    def chat_payload(self, stream: bool) -> dict:
        body = super().chat_payload(stream)
        body["chat_template_kwargs"] = {"enable_thinking": False}
        if stream:
            body["stream_options"] = {"include_usage": True}
        return body

    def check_health_generate(self) -> CheckOutcome:
        name = "health_generate"
        resp = self.client.request("GET", "/health_generate", auth=False, timeout=GEN_TIMEOUT)
        if resp.status != 200:
            return self._http_error(name, resp)
        return ok(name, client_wall_s=round(resp.elapsed_s, 3))

    def check_version(self) -> CheckOutcome:
        name = "version"
        resp = self.client.request("GET", "/version", auth=False, timeout=SIMPLE_TIMEOUT)
        if resp.status != 200:
            return self._http_error(name, resp)
        try:
            data = resp.json()
        except ValueError as exc:
            return fail(name, str(exc))
        version = data.get("version") if isinstance(data, dict) else None
        if not isinstance(version, str) or not version:
            return fail(name, "missing version string")
        self.runtime_version = version
        return ok(name, client_wall_s=round(resp.elapsed_s, 3))

    def check_metrics(self) -> CheckOutcome:
        name = "metrics"
        resp = self.client.request("GET", self._metrics_path(), auth=False, timeout=SIMPLE_TIMEOUT)
        if resp.status != 200:
            return self._http_error(name, resp)
        if not resp.text().strip():
            return fail(name, "empty /metrics body")
        return ok(name, client_wall_s=round(resp.elapsed_s, 3))

    def check_tokenize_roundtrip(self) -> CheckOutcome:
        name = "tokenize_roundtrip"
        bad = self._require_key(name)
        if bad:
            return bad
        started = time.monotonic()
        r1 = self.client.request(
            "POST", "/tokenize", body={"model": self.model, "prompt": TOKENIZE_TEXT},
            auth=True, timeout=SIMPLE_TIMEOUT,
        )
        if r1.status != 200:
            return fail(name, f"/tokenize HTTP {r1.status}: {snippet(r1.text()) or '(empty body)'}")
        try:
            d1 = r1.json()
        except ValueError as exc:
            return fail(name, f"/tokenize {exc}")
        tokens = d1.get("tokens") if isinstance(d1, dict) else None
        if (not isinstance(tokens, list) or not tokens
                or not all(_is_int(t) for t in tokens)):
            return fail(name, "/tokenize response missing token id list")
        r2 = self.client.request(
            "POST", "/detokenize", body={"model": self.model, "tokens": tokens},
            auth=True, timeout=SIMPLE_TIMEOUT,
        )
        if r2.status != 200:
            return fail(name, f"/detokenize HTTP {r2.status}: {snippet(r2.text()) or '(empty body)'}")
        try:
            d2 = r2.json()
        except ValueError as exc:
            return fail(name, f"/detokenize {exc}")
        text = None
        if isinstance(d2, dict):
            for key in ("prompt", "text", "content"):
                if isinstance(d2.get(key), str):
                    text = d2[key]
                    break
        if not isinstance(text, str) or not text.strip():
            return fail(name, "/detokenize response missing text")
        return ok(name, client_wall_s=round(time.monotonic() - started, 3))

    # ------------------------------------------------------------------ single-stream
    def _metrics_path(self) -> str:
        return self.endpoint.get("metrics_path") or "/metrics"

    def _metrics_both(self) -> tuple[dict, dict]:
        """Single GET returning (flat {name: total}, labelled {name: {labels: total}})."""
        path = self._metrics_path()
        resp = self.client.request("GET", path, auth=False, timeout=SIMPLE_TIMEOUT)
        if resp.status != 200:
            raise RuntimeError(f"GET {path} HTTP {resp.status} (body {len(resp.text())} bytes)")
        text = resp.text()
        return parse_prometheus(text), parse_prometheus_labelled(text)

    def _metrics_snapshot(self) -> dict:
        return self._metrics_both()[0]

    def _fetch_version(self) -> str | None:
        """Best-effort GET /version for run metadata (never fails the suite)."""
        try:
            resp = self.client.request("GET", "/version", auth=False, timeout=SIMPLE_TIMEOUT)
            if resp.status == 200:
                data = resp.json()
                version = data.get("version") if isinstance(data, dict) else None
                if isinstance(version, str) and version:
                    self.runtime_version = version
        except Exception:  # noqa: BLE001 - metadata probe is best effort
            pass
        return self.runtime_version

    def _resolve_spec_metrics(self, snapshot: dict) -> None:
        names = {}
        for key, aliases in SPEC_METRIC_ALIASES.items():
            names[key] = next((alias for alias in aliases if alias in snapshot), None)
        self._spec_names = names
        missing = [key for key in SPEC_REQUIRED_KEYS if not names.get(key)]
        if missing:
            expected = "; ".join(
                f"{key} ({' / '.join(SPEC_METRIC_ALIASES[key])})" for key in missing
            )
            self._spec_unavailable_reason = (
                f"vLLM {self._metrics_path()} missing spec_decode counters: {expected}"
            )
        else:
            self._spec_unavailable_reason = None
        self._runtime_probed = True

    def _spec_metrics_available(self) -> bool:
        return all(self._spec_names.get(key) for key in SPEC_REQUIRED_KEYS)

    def _spec_delta(self, before: dict, after: dict, key: str):
        name = self._spec_names.get(key)
        candidates = ([name] if name else []) + list(SPEC_METRIC_ALIASES[key])
        for candidate in candidates:
            if candidate in before and candidate in after:
                self._spec_names[key] = candidate
                return after[candidate] - before[candidate]
        return None

    def _check_spec_invariant(self, predicted_n, accepted, draft_steps) -> None:
        """Cross-check Δnum_drafts_total against predicted_n − accepted.

        With one output token emitted by the prefill step and possible tail truncation,
        predicted_n − accepted − drafts is ~0..1 per request; anything beyond
        SPEC_INVARIANT_TOLERANCE means wrong counters, contamination or version drift.
        """
        if predicted_n is None or accepted is None or draft_steps is None:
            return
        diff = int(predicted_n) - int(accepted) - int(draft_steps)
        if abs(diff) > SPEC_INVARIANT_TOLERANCE:
            raise RuntimeError(
                "spec_decode invariant mismatch: predicted_n "
                f"{int(predicted_n)} - accepted {int(accepted)} - Δnum_drafts_total "
                f"{int(draft_steps)} = {diff} (expected within ±{SPEC_INVARIANT_TOLERANCE}; "
                "counters misread, service contaminated or version semantics changed)"
            )

    def _require_metric_keys(self, snapshot: dict) -> None:
        required = (PREFILL_COUNT, PREFILL_SUM, DECODE_COUNT, DECODE_SUM)
        missing = [name for name in required if name not in snapshot]
        if missing:
            raise RuntimeError(
                f"vLLM {self._metrics_path()} missing required metrics: {', '.join(missing)}"
            )
        self._resolve_spec_metrics(snapshot)

    def preflight_single(self, suite_cfg: dict) -> None:
        """Best-effort runtime probe; request-time path still reports metrics errors."""
        try:
            self._probe_runtime_snapshot()
        except Exception:  # noqa: BLE001 - do not change single failure behavior
            pass

    def _probe_runtime_snapshot(self) -> dict:
        self._fetch_version()
        snapshot = self._metrics_snapshot()
        self._require_metric_keys(snapshot)
        return snapshot

    def preflight_spec_stats(self, suite_cfg: dict) -> None:
        """Probe version + spec counters; fail before any scored request with a reason."""
        self._fetch_version()
        try:
            snapshot = self._metrics_snapshot()
            self._require_metric_keys(snapshot)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"spec_stats unavailable: {exc}") from exc
        if self._spec_metrics_available():
            return
        # Counters may only be registered after the first speculative decode step:
        # send one tiny probe warmup and re-check before declaring unavailable.
        try:
            self._warmup_completion()
            self._wait_request_metrics(snapshot, timeout=30.0, require_exactly_one=False)
            snapshot = self._metrics_snapshot()
            self._require_metric_keys(snapshot)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"spec_stats unavailable: {self._spec_unavailable_reason} "
                f"(probe warmup failed: {exc}; vLLM {self.runtime_version or 'unknown'})"
            ) from exc
        if not self._spec_metrics_available():
            raise RuntimeError(
                f"spec_stats unavailable: {self._spec_unavailable_reason} "
                f"(vLLM {self.runtime_version or 'unknown'})"
            )

    def single_engine_meta(self) -> dict:
        if not self._runtime_probed:
            return {}
        available = self._spec_metrics_available()
        runtime = {
            "spec_decode": {
                "available": available,
                "source": "metrics",
                "metrics": {key: self._spec_names.get(key) for key in SPEC_COUNTER_KEYS},
                "reason": None if available else self._spec_unavailable_reason,
            }
        }
        if self.runtime_version:
            runtime["engine_version"] = self.runtime_version
        return {"runtime": runtime}

    @staticmethod
    def _delta(before: dict, after: dict, name: str):
        if name not in before or name not in after:
            return None
        return after[name] - before[name]

    def _wait_request_metrics(self, before: dict, timeout: float,
                              require_exactly_one: bool) -> dict:
        """Poll /metrics until this request's prefill/decode counters appear.

        With require_exactly_one=True a delta != 1 means another request overlapped
        (contamination) and is reported as an error instead of silently accepted.
        """
        deadline = time.monotonic() + timeout
        pre = dec = None
        while True:
            after = self._metrics_snapshot()
            self._require_metric_keys(after)
            pre = self._delta(before, after, PREFILL_COUNT)
            dec = self._delta(before, after, DECODE_COUNT)
            if pre is not None and dec is not None and pre >= 1 and dec >= 1:
                if require_exactly_one and (
                    int(round(pre)) != 1 or int(round(dec)) != 1
                ):
                    raise RuntimeError(
                        "vLLM per-request metrics contaminated by concurrent requests: "
                        f"delta prefill_count={pre:g}, delta decode_count={dec:g} "
                        "(expected both exactly 1; do not share the vLLM service while running single)"
                    )
                return after
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"vLLM {self._metrics_path()} did not report request prefill/decode counts "
                    f"within {timeout:g}s (delta prefill={pre!r}, delta decode={dec!r})"
                )
            time.sleep(0.1)

    def _warmup_completion(self) -> None:
        body = {
            "model": self.model,
            "prompt": prompts.random_token_ids(WARMUP_PROMPT_TOKENS, 7),
            "max_tokens": WARMUP_NPREDICT,
            "temperature": 0,
            "seed": 42,
            "ignore_eos": True,
            "stream": False,
        }
        resp = self.client.request("POST", "/v1/completions", body=body, auth=True, timeout=GEN_TIMEOUT)
        if resp.status != 200:
            raise RuntimeError(
                f"warmup /v1/completions HTTP {resp.status}: {snippet(resp.text()) or '(empty body)'}"
            )
        try:
            data = resp.json()
        except ValueError as exc:
            raise RuntimeError(f"warmup /v1/completions invalid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise RuntimeError("warmup /v1/completions response is not a JSON object")
        if data.get("error"):
            raise RuntimeError(
                "warmup /v1/completions server error: "
                + snippet(json.dumps(data["error"], ensure_ascii=False))
            )

    def warmup_single(self) -> None:
        before = self._metrics_snapshot()
        self._require_metric_keys(before)
        self._warmup_completion()
        # Wait until the warmup request's counters are visible so the first trial's
        # before-snapshot cannot include delayed warmup metrics.
        self._wait_request_metrics(before, timeout=30.0, require_exactly_one=False)

    # ------------------------------------------------------------------ ref440257 (text_exact)
    def _tokenize_chat(self, text: str) -> list[int]:
        """Tokenize one user message exactly as the chat route would (thinking off)."""
        if not isinstance(text, str) or not text:
            raise ValueError("vLLM chat tokenize requires a non-empty text prompt")
        if self._last_tokenize is not None and self._last_tokenize[0] == text:
            return list(self._last_tokenize[1])
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": text}],
            "add_generation_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        resp = self.client.request(
            "POST", "/tokenize", body=body, auth=True, timeout=GEN_TIMEOUT,
        )
        if resp.status != 200:
            raise RuntimeError(
                f"vLLM /tokenize HTTP {resp.status}: {snippet(resp.text()) or '(empty body)'}"
            )
        try:
            data = resp.json()
        except ValueError as exc:
            raise RuntimeError(f"vLLM /tokenize invalid JSON: {exc}") from exc
        tokens = data.get("tokens") if isinstance(data, dict) else None
        if not isinstance(tokens, list) or not tokens or not all(_is_int(t) for t in tokens):
            raise RuntimeError("vLLM /tokenize response missing integer token id list")
        count = data.get("count")
        if _is_int(count) and count != len(tokens):
            raise RuntimeError(
                f"vLLM /tokenize count={count} does not match tokens length {len(tokens)}"
            )
        self._last_tokenize = (text, list(tokens))
        return tokens

    def preflight_ref440257(self, suite_cfg: dict) -> None:
        """Require /version, /metrics and /tokenize before any scored request."""
        self._fetch_version()
        self._probe_runtime_snapshot()
        tokens = self._tokenize_chat("Evaluation harness tokenize probe.")
        if not tokens:
            raise RuntimeError("vLLM /tokenize returned no tokens")

    def count_text_tokens(self, text: str, npredict: int) -> int:
        return len(self._tokenize_chat(text))

    def prepare_text_prompt(self, text: str, npredict: int,
                            expected_tokens: int | None = None) -> PreparedPrompt:
        # Send the exact token ids produced by /tokenize so the server evaluates the
        # same sequence the counter measured (no second tokenizer pass / drift).
        tokens = self._tokenize_chat(text)
        if expected_tokens is not None and len(tokens) != expected_tokens:
            raise RuntimeError(
                f"exact text encoding returned {len(tokens)} tokens, expected {expected_tokens}"
            )
        return PreparedPrompt(
            prompt=list(tokens),
            prompt_tokens_sent=len(tokens),
            prompt_mode="text_exact",
            meta={"encoded": "tokenize_chat"},
        )

    def warmup_concurrency(self) -> None:
        # Concurrency does not read /metrics; only the warmup generation request is needed.
        self._warmup_completion()

    def prepare_single_prompt(self, target: int, trial: int, trial_tag: str, seed: int,
                              npredict: int, prompt_mode: str, retrieval: str) -> PreparedPrompt:
        if prompt_mode != "token_ids" or retrieval != "none":
            raise ValueError("vllm single supports only prompt_mode=token_ids and retrieval=none")
        tokens = prompts.random_token_ids(target, seed, prompts.DEFAULT_VOCAB_SIZE)
        return PreparedPrompt(
            prompt=tokens,
            prompt_tokens_sent=len(tokens),
            prompt_mode=prompt_mode,
        )

    def _stream_completion(self, prepared: PreparedPrompt, npredict: int,
                           timeout: float, ignore_eos: bool = True) -> dict:
        """One streaming /v1/completions request without any /metrics access."""
        body = {
            "model": self.model,
            "prompt": prepared.prompt,
            "max_tokens": npredict,
            "temperature": 0,
            "seed": prepared.seed if prepared.seed is not None else 42,
            "ignore_eos": bool(ignore_eos),
            "stream": True,
            "stream_options": {"include_usage": True},
            "cache_salt": secrets.token_hex(16),
        }
        conn, resp, t0 = self.client.open_stream(
            "POST", "/v1/completions", body=body, auth=True, timeout=timeout,
        )
        chunks = 0
        ttft = None
        text_parts: list[str] = []
        usage = None
        terminated = False
        try:
            if resp.status != 200:
                raw = resp.read()
                raise RuntimeError(f"HTTP {resp.status} (body {len(raw)} bytes)")
            content_type = ""
            for key, value in resp.getheaders():
                if key.lower() == "content-type":
                    content_type = value
                    break
            if "text/event-stream" not in content_type.lower():
                raw = resp.read()
                try:
                    obj = json.loads(raw.decode("utf-8", "replace"))
                except ValueError:
                    obj = None
                if isinstance(obj, dict) and obj.get("error"):
                    raise RuntimeError(
                        "server error: " + snippet(json.dumps(obj["error"], ensure_ascii=False))
                    )
                raise RuntimeError(
                    f"expected SSE stream (content-type {content_type!r}, body {len(raw)} bytes)"
                )
            while True:
                raw = resp.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", "replace").strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if not payload:
                    continue
                if payload == "[DONE]":
                    terminated = True
                    break
                try:
                    event = json.loads(payload)
                except ValueError as exc:
                    raise RuntimeError(f"invalid SSE JSON: {exc}") from exc
                if not isinstance(event, dict):
                    continue
                if event.get("error"):
                    raise RuntimeError(
                        "server error: " + snippet(json.dumps(event["error"], ensure_ascii=False))
                    )
                chunks += 1
                event_usage = event.get("usage")
                if isinstance(event_usage, dict) and (
                    event_usage.get("prompt_tokens") is not None
                    or event_usage.get("completion_tokens") is not None
                ):
                    usage = event_usage
                for choice in event.get("choices") or []:
                    if not isinstance(choice, dict):
                        continue
                    delta = choice.get("text")
                    if isinstance(delta, str) and delta:
                        if ttft is None:
                            ttft = time.monotonic() - t0
                        text_parts.append(delta)
                    if choice.get("finish_reason"):
                        terminated = True
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass
        wall = time.monotonic() - t0
        if chunks == 0:
            raise RuntimeError("no SSE data chunks received")
        if not terminated:
            raise RuntimeError("stream ended without finish_reason or [DONE]")
        if not isinstance(usage, dict):
            raise RuntimeError("stream usage missing (stream_options.include_usage) not honored")
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        if not _is_int(prompt_tokens) or not _is_int(completion_tokens):
            raise RuntimeError("stream usage missing integer prompt_tokens/completion_tokens")
        details = usage.get("prompt_tokens_details")
        cached_tokens = None
        if isinstance(details, dict) and _is_int(details.get("cached_tokens")):
            cached_tokens = details["cached_tokens"]
        return {
            "text": "".join(text_parts),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cached_tokens": cached_tokens,
            "client_wall_s": wall,
            "ttft_s": ttft,
        }

    def execute_single(self, prepared: PreparedPrompt, npredict: int,
                       timeout: float = SINGLE_TIMEOUT,
                       ignore_eos: bool = True) -> SingleFacts:
        before = self._metrics_snapshot()
        self._require_metric_keys(before)
        stream = self._stream_completion(prepared, npredict, timeout, ignore_eos=ignore_eos)
        prompt_tokens = stream["prompt_tokens"]
        completion_tokens = stream["completion_tokens"]
        cached_tokens = stream["cached_tokens"]

        after = self._wait_request_metrics(before, timeout=10.0, require_exactly_one=True)
        prefill_sum = self._delta(before, after, PREFILL_SUM)
        decode_sum = self._delta(before, after, DECODE_SUM)
        if prefill_sum is None or decode_sum is None:
            raise RuntimeError(
                f"vLLM {self._metrics_path()} missing prefill/decode time sums "
                f"({PREFILL_SUM} / {DECODE_SUM})"
            )
        prefill_ms = prefill_sum * 1000.0
        decode_ms = decode_sum * 1000.0
        prefill_kv = self._delta(before, after, PREFILL_KV_SUM)
        prefill_kv_int = int(round(prefill_kv)) if prefill_kv is not None else None

        drafts = self._spec_delta(before, after, "drafts")
        draft_tokens = self._spec_delta(before, after, "draft_tokens")
        accepted = self._spec_delta(before, after, "accepted")
        draft_steps = draft_n = draft_n_accepted = None
        if drafts is not None and draft_tokens is not None and accepted is not None:
            ds, dn, da = int(round(drafts)), int(round(draft_tokens)), int(round(accepted))
            if ds > 0 or dn > 0:
                draft_steps, draft_n, draft_n_accepted = ds, dn, da
                if completion_tokens == npredict:
                    self._check_spec_invariant(completion_tokens, draft_n_accepted, draft_steps)

        cached_ok = (cached_tokens == 0) if cached_tokens is not None else None
        kv_ok = (prefill_kv_int == prompt_tokens) if prefill_kv_int is not None else None
        if cached_ok is None and kv_ok is None:
            no_cache_verified = None
        else:
            no_cache_verified = bool(
                cached_ok is not False and kv_ok is not False and (cached_ok is True or kv_ok is True)
            )
        cache_n = cached_tokens
        if cache_n is None and prefill_kv_int is not None:
            cache_n = max(prompt_tokens - prefill_kv_int, 0)

        return SingleFacts(
            text=stream["text"],
            prompt_tokens_sent=prepared.prompt_tokens_sent,
            prompt_n=prompt_tokens,
            cache_n=cache_n,
            no_cache_verified=no_cache_verified,
            usage_prompt_tokens=prompt_tokens,
            predicted_n=completion_tokens,
            usage_completion_tokens=completion_tokens,
            prefill_ms=prefill_ms,
            decode_ms=decode_ms,
            client_wall_s=stream["client_wall_s"],
            ttft_s=stream["ttft_s"],
            draft_n=draft_n,
            draft_n_accepted=draft_n_accepted,
            draft_steps=draft_steps,
        )

    def execute_spec_prompt(self, prompt_text: str, npredict: int,
                            timeout: float = SINGLE_TIMEOUT) -> SingleFacts:
        """One fixed-text request for spec_stats: per-request /metrics delta incl. per-pos counters."""
        if not isinstance(prompt_text, str) or not prompt_text.strip():
            raise ValueError("spec_stats prompt_text must be a non-empty string")
        before, before_lab = self._metrics_both()
        self._require_metric_keys(before)
        prepared = PreparedPrompt(prompt=prompt_text, prompt_tokens_sent=0, prompt_mode="text")
        stream = self._stream_completion(prepared, npredict, timeout)
        prompt_tokens = stream["prompt_tokens"]
        completion_tokens = stream["completion_tokens"]
        cached_tokens = stream["cached_tokens"]

        self._wait_request_metrics(before, timeout=10.0, require_exactly_one=True)
        after, after_lab = self._metrics_both()
        prefill_sum = self._delta(before, after, PREFILL_SUM)
        decode_sum = self._delta(before, after, DECODE_SUM)
        if prefill_sum is None or decode_sum is None:
            raise RuntimeError(
                f"vLLM {self._metrics_path()} missing prefill/decode time sums "
                f"({PREFILL_SUM} / {DECODE_SUM})"
            )
        prefill_ms = prefill_sum * 1000.0
        decode_ms = decode_sum * 1000.0
        prefill_kv = self._delta(before, after, PREFILL_KV_SUM)
        prefill_kv_int = int(round(prefill_kv)) if prefill_kv is not None else None

        drafts = self._spec_delta(before, after, "drafts")
        draft_tokens = self._spec_delta(before, after, "draft_tokens")
        accepted = self._spec_delta(before, after, "accepted")
        draft_steps = draft_n = draft_n_accepted = None
        if drafts is not None and draft_tokens is not None and accepted is not None:
            ds, dn, da = int(round(drafts)), int(round(draft_tokens)), int(round(accepted))
            if ds > 0 or dn > 0:
                draft_steps, draft_n, draft_n_accepted = ds, dn, da
                if completion_tokens == npredict:
                    self._check_spec_invariant(completion_tokens, draft_n_accepted, draft_steps)

        pos_accepted = None
        pos_name = self._spec_names.get("accepted_per_pos")
        if pos_name and draft_steps:
            before_pos = prometheus_positions(before_lab, pos_name)
            after_pos = prometheus_positions(after_lab, pos_name)
            if after_pos:
                pos_accepted = {
                    pos: int(round(after_pos[pos] - before_pos.get(pos, 0.0)))
                    for pos in sorted(after_pos)
                }

        cached_ok = (cached_tokens == 0) if cached_tokens is not None else None
        kv_ok = (prefill_kv_int == prompt_tokens) if prefill_kv_int is not None else None
        if cached_ok is None and kv_ok is None:
            no_cache_verified = None
        else:
            no_cache_verified = bool(
                cached_ok is not False and kv_ok is not False and (cached_ok is True or kv_ok is True)
            )
        cache_n = cached_tokens
        if cache_n is None and prefill_kv_int is not None:
            cache_n = max(prompt_tokens - prefill_kv_int, 0)

        return SingleFacts(
            text=stream["text"],
            prompt_tokens_sent=None,
            prompt_n=prompt_tokens,
            cache_n=cache_n,
            no_cache_verified=no_cache_verified,
            usage_prompt_tokens=prompt_tokens,
            predicted_n=completion_tokens,
            usage_completion_tokens=completion_tokens,
            prefill_ms=prefill_ms,
            decode_ms=decode_ms,
            client_wall_s=stream["client_wall_s"],
            ttft_s=stream["ttft_s"],
            draft_n=draft_n,
            draft_n_accepted=draft_n_accepted,
            draft_steps=draft_steps,
            extra={"pos_accepted": pos_accepted},
        )

    def execute_concurrency_stream(self, prepared: PreparedPrompt, npredict: int,
                                   timeout: float = SINGLE_TIMEOUT) -> SingleFacts:
        """One stream of a concurrent batch: no /metrics (per-request deltas are unusable).

        No-cache verification relies on the unique cache_salt + random token ids and
        usage.prompt_tokens_details.cached_tokens == 0 (enabled by --enable-prompt-tokens-details).
        """
        stream = self._stream_completion(prepared, npredict, timeout)
        cached_tokens = stream["cached_tokens"]
        return SingleFacts(
            text=stream["text"],
            prompt_tokens_sent=prepared.prompt_tokens_sent,
            prompt_n=stream["prompt_tokens"],
            cache_n=cached_tokens,
            no_cache_verified=(cached_tokens == 0) if cached_tokens is not None else None,
            usage_prompt_tokens=stream["prompt_tokens"],
            predicted_n=stream["completion_tokens"],
            usage_completion_tokens=stream["completion_tokens"],
            client_wall_s=stream["client_wall_s"],
            ttft_s=stream["ttft_s"],
        )
