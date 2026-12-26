"""Protocol adapter base: transport/auth, response parsing, per-check assertions.

Adapters only perform HTTP calls and turn responses into CheckOutcome objects.
Smoke suite orchestration, summary assembly and result writing live in eval/harness/suites/smoke.py.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from .. import probe, runtime

HEALTH_TIMEOUT = 10.0
SIMPLE_TIMEOUT = 10.0
GEN_TIMEOUT = 300.0
SINGLE_TIMEOUT = 7200.0

CHAT_PROMPT = "Say hello in one short sentence."
CHAT_MAX_TOKENS = 16


@dataclass
class CheckOutcome:
    name: str
    passed: bool
    error: str | None = None
    fields: dict = field(default_factory=dict)


@dataclass
class PreparedPrompt:
    """Prompt payload built for one single-stream trial."""
    prompt: object
    prompt_tokens_sent: int
    prompt_mode: str
    meta: dict = field(default_factory=dict)
    # Per-trial sampling seed. ``None`` keeps the harness-wide default (42), so
    # fixed-prompt suites keep bit-comparable requests; quality's multi-seeded
    # cases set it to make repeats draw different samples (SPEC §6.7).
    seed: int | None = None


@dataclass
class SingleFacts:
    """Raw facts extracted from one streaming single-stream request.

    ``text`` holds generated content for retrieval checks and is never written to
    results. Adapters fill every field they can extract; missing values stay None.
    """
    text: str = ""
    prompt_tokens_sent: int | None = None
    prompt_n: int | None = None
    cache_n: int | None = None
    no_cache_verified: bool | None = None
    usage_prompt_tokens: int | None = None
    predicted_n: int | None = None
    usage_completion_tokens: int | None = None
    prefill_ms: float | None = None
    decode_ms: float | None = None
    client_wall_s: float | None = None
    ttft_s: float | None = None
    draft_n: int | None = None
    draft_n_accepted: int | None = None
    draft_steps: int | None = None
    extra: dict = field(default_factory=dict)


def ok(name: str, **fields) -> CheckOutcome:
    return CheckOutcome(name, True, None, fields)


def fail(name: str, error: str) -> CheckOutcome:
    return CheckOutcome(name, False, str(error)[:300], {})


def snippet(text: str, limit: int = 160) -> str:
    flat = " ".join(text.split())
    return flat[:limit]


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


class BaseAdapter:
    """Common OpenAI-ish checks shared by all three engines; subclasses override differences."""

    name = ""
    default_checks = ("health", "auth", "models", "chat", "chat_stream")

    # single-stream suite capability declaration (SPEC §6.2)
    single_prompt_modes: tuple[str, ...] = ()
    single_retrieval_modes: tuple[str, ...] = ()
    single_no_cache_method = ""
    single_metric_source: dict = {}

    # concurrency suite capability declaration (SPEC §6.4)
    concurrency_prompt_modes: tuple[str, ...] = ()
    concurrency_no_cache_method = ""
    concurrency_metric_source: dict = {}

    # spec_stats suite capability declaration (SPEC §6.5)
    spec_stats_sources: tuple[str, ...] = ()
    spec_no_cache_method = ""
    spec_metric_source: dict = {}

    # ref440257 suite capability declaration (SPEC §6.3): requires text_exact
    ref440257_prompt_modes: tuple[str, ...] = ()
    ref440257_no_cache_method = ""
    ref440257_metric_source: dict = {}

    # conformance suite capability declaration (SPEC §6.6): check IDs implemented by this adapter
    conformance_checks: tuple[str, ...] = ()

    # quality suite capability declaration (SPEC §6.7): requires text_exact and
    # early-EOS-allowed execution (adapter sends ignore_eos=false)
    quality_prompt_modes: tuple[str, ...] = ()
    quality_no_cache_method = ""
    quality_metric_source: dict = {}

    def __init__(self, config: dict, client, key_error: str | None = None):
        self.config = config
        self.client = client
        self.key_error = key_error  # reason string only; never holds key material
        self.endpoint = config["endpoint"]
        self.model = self.endpoint["model"]

    # ------------------------------------------------------------------ dispatch
    def run_check(self, name: str) -> CheckOutcome:
        fn = getattr(self, "check_" + name, None)
        if fn is None or not callable(fn):
            return fail(name, f"unsupported check: {name!r}")
        try:
            outcome = fn()
        except Exception as exc:  # noqa: BLE001 - record transport errors as failed check
            return fail(name, f"{type(exc).__name__}: {exc}")
        outcome.name = name
        return outcome

    # ------------------------------------------------------------------ helpers
    def _require_key(self, name: str) -> CheckOutcome | None:
        if self.key_error:
            return fail(name, f"api key unavailable: {self.key_error}")
        return None

    def _http_error(self, name: str, resp) -> CheckOutcome:
        body = snippet(resp.text()) or "(empty body)"
        return fail(name, f"HTTP {resp.status}: {body}")

    def _server_error(self, name: str, err) -> CheckOutcome:
        return fail(name, "server error: " + snippet(json.dumps(err, ensure_ascii=False)))

    # ------------------------------------------------------------------ single-stream suite
    def validate_single_config(self, suite_cfg: dict) -> None:
        """Check adapter capability before any request (fail fast, no silent fallback)."""
        mode = suite_cfg.get("prompt_mode")
        retrieval = suite_cfg.get("retrieval", "none")
        if mode not in self.single_prompt_modes:
            supported = ", ".join(self.single_prompt_modes) or "none"
            raise ValueError(
                f"adapter {self.name} does not support prompt_mode={mode!r} "
                f"(supported: {supported})"
            )
        if retrieval not in self.single_retrieval_modes:
            supported = ", ".join(self.single_retrieval_modes) or "none"
            raise ValueError(
                f"adapter {self.name} does not support retrieval={retrieval!r} "
                f"(supported: {supported})"
            )

    def preflight_single(self, suite_cfg: dict) -> None:
        """Optional adapter-side preparation before warmup (must not send requests)."""
        return None

    def warmup_single(self) -> None:
        """Short request that is not counted in results (SPEC §5.1)."""
        raise NotImplementedError

    def prepare_single_prompt(self, target: int, trial: int, trial_tag: str, seed: int,
                              npredict: int, prompt_mode: str, retrieval: str) -> PreparedPrompt:
        raise NotImplementedError

    def execute_single(self, prepared: PreparedPrompt, npredict: int,
                       timeout: float = SINGLE_TIMEOUT,
                       ignore_eos: bool = True) -> SingleFacts:
        raise NotImplementedError

    def single_engine_meta(self) -> dict:
        """Optional engine metadata known after probing (e.g. Strata active profile)."""
        return {}

    # ------------------------------------------------------------------ concurrency suite
    def validate_concurrency_config(self, suite_cfg: dict) -> None:
        """Check adapter capability before any request (fail fast, no silent fallback)."""
        if not self.concurrency_prompt_modes:
            raise ValueError(f"adapter {self.name} does not support the concurrency suite")
        mode = suite_cfg.get("prompt_mode", "token_ids")
        if mode not in self.concurrency_prompt_modes:
            supported = ", ".join(self.concurrency_prompt_modes)
            raise ValueError(
                f"adapter {self.name} does not support concurrency prompt_mode={mode!r} "
                f"(supported: {supported})"
            )

    def preflight_concurrency(self, suite_cfg: dict) -> dict:
        """Return runtime concurrency facts before warmup (must not send generation requests).

        Default: trust limits.max_streams. Adapters that can query the running server
        (Avalon /props total_slots) override this and must fail on config/runtime drift.
        """
        cap = self.config["limits"]["max_streams"]
        if not _is_int(cap) or cap < 1:
            raise RuntimeError("limits.max_streams must be a positive integer")
        return {"max_streams": cap, "source": "config"}

    def warmup_concurrency(self) -> None:
        """Short warmup request (not counted in results)."""
        self.warmup_single()

    def prepare_concurrency_prompt(self, target: int, stream_index: int, stream_tag: str,
                                   seed: int, npredict: int) -> PreparedPrompt:
        return self.prepare_single_prompt(
            target, stream_index, stream_tag, seed, npredict, "token_ids", "none"
        )

    def execute_concurrency_stream(self, prepared: PreparedPrompt, npredict: int,
                                   timeout: float = SINGLE_TIMEOUT) -> SingleFacts:
        """One stream of a concurrent batch. Must be thread-safe and do no batch-wide metric polling."""
        return self.execute_single(prepared, npredict, timeout=timeout)

    # ------------------------------------------------------------------ spec_stats suite (SPEC §6.5)
    def validate_spec_stats_config(self, suite_cfg: dict) -> None:
        """Check adapter capability before any request (fail fast, no silent fallback)."""
        source = suite_cfg.get("source")
        if source not in self.spec_stats_sources:
            supported = ", ".join(self.spec_stats_sources) or "none"
            raise ValueError(
                f"adapter {self.name} does not support spec_stats source={source!r} "
                f"(supported: {supported})"
            )

    def preflight_spec_stats(self, suite_cfg: dict) -> None:
        """Probe required metric counters before warmup; raise with an explicit reason."""
        return None

    def warmup_spec_stats(self) -> None:
        """Short warmup request that is not counted in results (SPEC §5.1)."""
        self.warmup_single()

    def execute_spec_prompt(self, prompt_text: str, npredict: int,
                            timeout: float = SINGLE_TIMEOUT) -> SingleFacts:
        """One fixed-text spec_stats request; raw draft counters go into SingleFacts."""
        raise NotImplementedError

    # ------------------------------------------------------------------ ref440257 suite (SPEC §6.3)
    def validate_ref440257_config(self, suite_cfg: dict) -> None:
        """Check adapter capability before any request (fail fast, no silent fallback)."""
        if "text_exact" not in self.ref440257_prompt_modes:
            raise ValueError(
                f"adapter {self.name} does not support the ref440257 suite "
                "(requires prompt_mode='text_exact' with exact server-tokenizer encoding)"
            )

    def preflight_ref440257(self, suite_cfg: dict) -> None:
        """Optional adapter-side encoder readiness check before warmup (no scored requests)."""
        return None

    # ------------------------------------------------------------------ conformance suite (SPEC §6.6)
    def validate_conformance_config(self, suite_cfg: dict) -> None:
        """Check adapter capability for configured conformance checks before any request."""
        unsupported = [n for n in suite_cfg.get("checks", []) if n not in self.conformance_checks]
        if unsupported:
            supported = ", ".join(self.conformance_checks) or "none"
            raise ValueError(
                f"adapter {self.name} does not support conformance check(s): "
                + ", ".join(unsupported) + f" (supported: {supported})"
            )

    def warmup_ref440257(self) -> None:
        """Short warmup request that is not counted in results (SPEC §5.1)."""
        self.warmup_single()

    # ------------------------------------------------------------------ quality suite (SPEC §6.7)
    def validate_quality_config(self, suite_cfg: dict) -> None:
        """Check adapter capability before any request (fail fast, no silent fallback)."""
        if "text_exact" not in self.quality_prompt_modes:
            raise ValueError(
                f"adapter {self.name} does not support the quality suite "
                "(requires prompt_mode='text_exact' with exact server-tokenizer encoding)"
            )

    def preflight_quality(self, suite_cfg: dict) -> None:
        """Encoder readiness check before warmup; delegates to the ref440257 probe."""
        return self.preflight_ref440257(suite_cfg)

    def warmup_quality(self) -> None:
        """Short warmup request that is not counted in results (SPEC §5.1)."""
        self.warmup_single()

    def execute_quality_prompt(self, prepared: PreparedPrompt, npredict: int,
                               timeout: float = SINGLE_TIMEOUT) -> SingleFacts:
        """One quality trial request; early EOS allowed (adapter sends ignore_eos=false)."""
        return self.execute_single(prepared, npredict, timeout=timeout, ignore_eos=False)

    def count_text_tokens(self, text: str, npredict: int) -> int:
        """Count tokens the server evaluates for a text prompt (same template as execution)."""
        raise NotImplementedError

    def prepare_text_prompt(self, text: str, npredict: int,
                            expected_tokens: int | None = None) -> PreparedPrompt:
        """Build a text_exact prompt; exact token count comes from the adapter's own counter."""
        count = self.count_text_tokens(text, npredict)
        if expected_tokens is not None and count != expected_tokens:
            raise RuntimeError(
                f"exact text encoding returned {count} tokens, expected {expected_tokens}"
            )
        return PreparedPrompt(
            prompt=text,
            prompt_tokens_sent=count,
            prompt_mode="text_exact",
        )

    def execute_ref_prompt(self, prepared: PreparedPrompt, npredict: int,
                           timeout: float = SINGLE_TIMEOUT) -> SingleFacts:
        """One ref440257 trial request (text prepared by prepare_text_prompt)."""
        return self.execute_single(prepared, npredict, timeout=timeout)

    # ------------------------------------------------------------------ common checks
    def check_health(self) -> CheckOutcome:
        name = "health"
        resp = self.client.request("GET", "/health", auth=False, timeout=HEALTH_TIMEOUT)
        if resp.status != 200:
            return self._http_error(name, resp)
        body = resp.text().strip()
        if body:
            try:
                data = json.loads(body)
            except ValueError:
                return fail(name, "non-JSON /health body")
            if isinstance(data, dict):
                if data.get("error"):
                    return self._server_error(name, data["error"])
                status = data.get("status")
                if status is not None and status != "ok":
                    return fail(name, f"status={status!r}")
        return ok(name, client_wall_s=round(resp.elapsed_s, 3))

    def check_auth(self) -> CheckOutcome:
        name = "auth"
        resp = self.client.request("GET", "/v1/models", auth=False, timeout=SIMPLE_TIMEOUT)
        if resp.status not in (401, 403):
            return fail(name, f"expected HTTP 401 without API key, got HTTP {resp.status}")
        return ok(name, client_wall_s=round(resp.elapsed_s, 3))

    def check_models(self) -> CheckOutcome:
        name = "models"
        bad = self._require_key(name)
        if bad:
            return bad
        resp = self.client.request("GET", "/v1/models", auth=True, timeout=SIMPLE_TIMEOUT)
        if resp.status != 200:
            return self._http_error(name, resp)
        try:
            data = resp.json()
        except ValueError as exc:
            return fail(name, str(exc))
        if not isinstance(data, dict):
            return fail(name, "response is not a JSON object")
        models = data.get("data")
        if not isinstance(models, list) or not models:
            return fail(name, "model list is empty")
        for item in models:
            if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item["id"]:
                return fail(name, "model entry missing string id")
        return ok(name, client_wall_s=round(resp.elapsed_s, 3))

    def chat_payload(self, stream: bool) -> dict:
        return {
            "model": self.model,
            "messages": [{"role": "user", "content": CHAT_PROMPT}],
            "max_tokens": CHAT_MAX_TOKENS,
            "temperature": 0,
            "seed": 42,
            "stream": bool(stream),
        }

    def check_chat(self) -> CheckOutcome:
        name = "chat"
        bad = self._require_key(name)
        if bad:
            return bad
        resp = self.client.request(
            "POST", "/v1/chat/completions", body=self.chat_payload(False),
            auth=True, timeout=GEN_TIMEOUT,
        )
        if resp.status != 200:
            return self._http_error(name, resp)
        try:
            data = resp.json()
        except ValueError as exc:
            return fail(name, str(exc))
        if not isinstance(data, dict):
            return fail(name, "response is not a JSON object")
        if data.get("error"):
            return self._server_error(name, data["error"])
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            return fail(name, "no choices in response")
        first = choices[0] if isinstance(choices[0], dict) else {}
        msg = first.get("message") if isinstance(first.get("message"), dict) else {}
        text = "".join(
            part for part in (msg.get("content"), msg.get("reasoning_content"))
            if isinstance(part, str)
        )
        if not text.strip():
            return fail(name, "empty message content/reasoning_content")
        fields = {"client_wall_s": round(resp.elapsed_s, 3), "npredict": CHAT_MAX_TOKENS}
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        timings = data.get("timings") if isinstance(data.get("timings"), dict) else {}
        predicted = usage.get("completion_tokens")
        if predicted is None:
            predicted = timings.get("predicted_n")
        if _is_int(predicted) and predicted >= 0:
            fields["predicted_n"] = predicted
        return CheckOutcome(name, True, None, fields)

    def check_chat_stream(self) -> CheckOutcome:
        name = "chat_stream"
        bad = self._require_key(name)
        if bad:
            return bad
        started = time.monotonic()
        try:
            conn, resp, t0 = self.client.open_stream(
                "POST", "/v1/chat/completions", body=self.chat_payload(True),
                auth=True, timeout=GEN_TIMEOUT,
            )
        except Exception as exc:  # noqa: BLE001
            return fail(name, f"{type(exc).__name__}: {exc}")
        try:
            return self._read_chat_stream(name, resp, t0, started)
        except Exception as exc:  # noqa: BLE001
            return fail(name, f"{type(exc).__name__}: {exc}")
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass

    def _read_chat_stream(self, name: str, resp, t0: float, started: float) -> CheckOutcome:
        if resp.status != 200:
            body = resp.read().decode("utf-8", "replace")
            return fail(name, f"HTTP {resp.status}: {snippet(body) or '(empty body)'}")
        chunks = 0
        ttft = None
        saw_text = False
        terminated = False
        predicted = None
        while True:
            raw = resp.readline()
            if not raw:
                break
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                terminated = True
                break
            if not payload:
                continue
            try:
                event = json.loads(payload)
            except ValueError as exc:
                return fail(name, f"invalid SSE JSON: {exc}")
            if not isinstance(event, dict):
                continue
            if event.get("error"):
                return self._server_error(name, event["error"])
            chunks += 1
            usage = event.get("usage")
            if isinstance(usage, dict) and _is_int(usage.get("completion_tokens")):
                predicted = usage["completion_tokens"]
            for choice in event.get("choices") or []:
                if not isinstance(choice, dict):
                    continue
                delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
                has_text = any(
                    isinstance(delta.get(key), str) and delta.get(key)
                    for key in ("content", "reasoning_content")
                )
                if has_text and not saw_text:
                    saw_text = True
                    ttft = time.monotonic() - t0
                if choice.get("finish_reason"):
                    terminated = True
        wall = time.monotonic() - started
        if chunks == 0:
            return fail(name, "no SSE data chunks received")
        if not saw_text:
            return fail(name, "stream produced no content/reasoning delta")
        if not terminated:
            return fail(name, "stream ended without [DONE] or finish_reason")
        fields = {"client_wall_s": round(wall, 3)}
        if ttft is not None:
            fields["ttft_s"] = round(ttft, 3)
        if _is_int(predicted) and predicted >= 0:
            fields["predicted_n"] = predicted
        return CheckOutcome(name, True, None, fields)

    def check_props(self) -> CheckOutcome:
        """llama.cpp-style /props (Avalon, Strata): n_ctx and total_slots must be present."""
        name = "props"
        bad = self._require_key(name)
        if bad:
            return bad
        resp = self.client.request("GET", "/props", auth=True, timeout=SIMPLE_TIMEOUT)
        if resp.status != 200:
            return self._http_error(name, resp)
        try:
            data = resp.json()
        except ValueError as exc:
            return fail(name, str(exc))
        if not isinstance(data, dict):
            return fail(name, "response is not a JSON object")
        n_ctx = data.get("n_ctx")
        if n_ctx is None:
            dgs = data.get("default_generation_settings")
            if isinstance(dgs, dict):
                n_ctx = dgs.get("n_ctx")
        slots = data.get("total_slots")
        if not _is_int(n_ctx) or n_ctx <= 0:
            return fail(name, "missing n_ctx in /props")
        if not _is_int(slots) or slots < 1:
            return fail(name, "missing total_slots in /props")
        return ok(name, client_wall_s=round(resp.elapsed_s, 3))

    def check_deployment_probe(self) -> CheckOutcome:
        """smoke deployment_probe（SPEC §6.1）：部署后专项探测——启动参数 / 显存 / 内存。

        进程匹配 pattern 取 suites.smoke.probe.process_pattern（缺配置即 fail，不静默跳过）。
        通过判据：进程找到 + cmdline 可读 + ≥1 张卡显存 total 可读且 >0 + MemAvailable 可读。
        证据（已脱敏的 cmdline、sysfs/fdinfo/meminfo/status/smaps）无论成败都写入行内 probe
        字段，故失败时直接构造 CheckOutcome（fail() 会丢弃 fields）。不发任何 HTTP 请求。
        """
        name = "deployment_probe"
        probe_cfg = ((self.config.get("suites") or {}).get("smoke") or {}).get("probe") or {}
        pattern = probe_cfg.get("process_pattern")
        if not isinstance(pattern, str) or not pattern:
            return fail(name, "suites.smoke.probe.process_pattern is required for deployment_probe")
        collector = runtime.get().probe_collector or probe.collect
        evidence = collector(pattern)
        cards_ok = any(
            isinstance(card, dict) and (card.get("total_bytes") or 0) > 0
            for card in (evidence.get("vram_cards") or {}).values()
        )
        mem_ok = bool((evidence.get("meminfo") or {}).get("mem_available_bytes"))
        reasons = []
        if evidence.get("pid") is None:
            reasons.append("deployment process not found")
        if evidence.get("cmdline") is None:
            reasons.append("cmdline unreadable")
        if not cards_ok:
            reasons.append("no VRAM card with readable total")
        if not mem_ok:
            reasons.append("MemAvailable unreadable")
        if reasons:
            detail = "; ".join(reasons + list(evidence.get("errors") or []))[:300]
            return CheckOutcome(name, False, detail, {"probe": evidence})
        return CheckOutcome(name, True, None, {"probe": evidence})
