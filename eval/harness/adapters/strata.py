"""Strata-rdna3 adapter: /health needs loaded=true; chat uses enable_thinking=false.

Single-stream uses exact-length text prompts encoded with the engine's own tokenizer
and chat template (loaded from the remote fork source + run config), streaming chat
completions, and server timings / usage for metrics.
"""
from __future__ import annotations

import json
import re
import secrets
import sys
import time
from pathlib import Path

from .. import prompts
from .conformance import ConformanceMixin
from .base import (
    BaseAdapter,
    GEN_TIMEOUT,
    HEALTH_TIMEOUT,
    SINGLE_TIMEOUT,
    PreparedPrompt,
    SingleFacts,
    _is_int,
    fail,
    ok,
    snippet,
)

_PROFILE_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_MIRROR_RE = re.compile(r"^[A-Za-z0-9._-]+$")
WARMUP_TEXT = "Explain in one short sentence how a refrigerator works."
WARMUP_NPREDICT = 64


class _LocalEncodeService:
    """Server-compatible prompt encoder built from the synced local mirror.

    Mirrors ``Service.render_prompt`` / ``Service.encode_prompt`` from
    ``serve/server.py`` without importing the engine's ROCm/heavy dependencies.
    """

    def __init__(self, tok, template, family, literals, qwen4_dialect,
                 mark_think_literals, unmark_think_literals):
        self.tok = tok
        self.template = template
        self.family = family
        self.literals = literals
        self._qwen4_dialect = qwen4_dialect
        self._mark_think_literals = mark_think_literals
        self._unmark_think_literals = unmark_think_literals

    def render_prompt(self, messages, tools, kwargs) -> str:
        if self.family == "qwen4":
            return self.template.render(
                messages, tools=tools, **self._qwen4_dialect.template_kwargs(kwargs))
        return self.template.render(messages, tools=tools, **kwargs)

    def encode_prompt(self, messages, tools, kwargs, store: bool = True) -> list[int]:
        del store
        marked, marked_tools, changed = self._mark_think_literals(
            messages, tools, self.literals)
        prompt = self.render_prompt(marked, marked_tools, kwargs)
        plain = ()
        if changed:
            prompt, plain = self._unmark_think_literals(prompt, self.literals)
        return (self.tok.encode(prompt, parse_special=True, plain=plain)
                if plain else self.tok.encode(prompt, parse_special=True))


def _openai_to_messages(payload: dict):
    """Indirection over serve.frontend.openai_to_messages (tests replace this)."""
    from serve.frontend import openai_to_messages
    return openai_to_messages(payload)


class StrataAdapter(ConformanceMixin, BaseAdapter):
    name = "strata"
    default_checks = ("health", "auth", "models", "chat", "chat_stream", "props")
    conformance_checks = ("large_payload_multiturn",)

    single_prompt_modes = ("text_exact",)
    single_retrieval_modes = ("none", "codes")
    single_no_cache_method = "cache_prompt_false+server_cache_on+cache_buster_head"
    single_metric_source = {
        "prefill_tok_s": "timings",
        "decode_tok_s": "timings",
        "decode_step_tok_s": "timings",
        "e2e_tok_s": "client",
        "ttft_s": "client",
        "client_wall_s": "client",
        "draft_accept_rate": "timings",
        "mean_accept_len": "timings",
    }
    # ref440257 suite (SPEC §6.3): exact-length text via the server's own tokenizer + template
    ref440257_prompt_modes = ("text_exact",)
    # NIAH 文本自带每 trial 唯一的 trial_tag（长度仍需精确到 target），因此不加 nonce 头，
    # 冷 prefill 靠每请求 cache_prompt=false 保证；cache_n==0 断言不变。
    ref440257_no_cache_method = "cache_prompt_false+server_cache_on+unique_niah_text"
    ref440257_metric_source = single_metric_source

    # quality suite (SPEC §6.7): same text_exact path; OpenAI chat stops on EOS naturally,
    # so the ignore_eos flag is accepted but has no effect here
    quality_prompt_modes = ("text_exact",)
    # 题面固定（评分依赖原文），不能加 nonce 头：冷 prefill 只靠 cache_prompt=false，
    # cache_n 仍逐条记录并由 no_cache_verified 断言。
    quality_no_cache_method = "cache_prompt_false+server_cache_on+fixed_prompts"
    quality_metric_source = single_metric_source

    def __init__(self, config: dict, client, key_error: str | None = None):
        super().__init__(config, client, key_error=key_error)
        self._strata_service = None
        self._strata_model = None
        self._active_profile = None

    def check_health(self):
        name = "health"
        resp = self.client.request("GET", "/health", auth=False, timeout=HEALTH_TIMEOUT)
        if resp.status != 200:
            return fail(name, f"HTTP {resp.status}: {snippet(resp.text()) or '(empty body)'}")
        try:
            data = resp.json()
        except ValueError:
            return fail(name, "non-JSON /health body")
        if not isinstance(data, dict):
            return fail(name, "/health body is not a JSON object")
        status = data.get("status")
        if status != "ok":
            return fail(name, f"status={status!r}")
        if data.get("loaded") is not True:
            return fail(name, f"model not loaded (loaded={data.get('loaded')!r})")
        return ok(name, client_wall_s=round(resp.elapsed_s, 3))

    def chat_payload(self, stream: bool) -> dict:
        body = super().chat_payload(stream)
        body["cache_prompt"] = False
        body["chat_template_kwargs"] = {"enable_thinking": False}
        if stream:
            body["stream_options"] = {"include_usage": True}
        return body

    # ------------------------------------------------------------------ single-stream
    def _build_encoder(self):
        """Build the exact encoder from the local tokenizer mirror.

        Strata has no HTTP /tokenize endpoint, so text_exact encoding is done locally
        with the server's own tokenizer + chat template (synced by ``sync-encoder``).
        No source code or model data is read from the target host at eval time.
        """
        mirror_rel = (self.config.get("remote") or {}).get("local_encoder_dir")
        if not mirror_rel:
            raise RuntimeError(
                "strata text_exact requires remote.local_encoder_dir; run: "
                "python eval/harness/cli.py sync-encoder --engine engine-strata-rdna3")
        return self._build_local_encoder(mirror_rel)

    def _build_local_encoder(self, mirror_rel: str):
        """Build the exact encoder from the local mirror (cli.py sync-encoder)."""
        from ..engine_config import repo_root
        if ".." in mirror_rel.split("/") or not _MIRROR_RE.match(mirror_rel.replace("/", "")):
            raise RuntimeError(f"unsafe remote.local_encoder_dir: {mirror_rel!r}")
        mirror = (repo_root() / mirror_rel).resolve()
        tok_dir = mirror / "tokenizer"
        if not (tok_dir / "vocab.json").is_file():
            raise RuntimeError(
                f"Strata local encoder mirror missing at {mirror}; run: "
                "python eval/harness/cli.py sync-encoder --engine engine-strata-rdna3")
        for entry in (str(mirror), str(mirror / "tools")):
            if entry not in sys.path:
                sys.path.insert(0, entry)
        from serve.frontend import (
            ChatTemplate, literal_tags, mark_think_literals, unmark_think_literals,
        )
        from serve import qwen4_dialect
        import strata_tokenizer as ST

        vocab = json.loads((tok_dir / "vocab.json").read_text(encoding="utf-8"))
        tokens = [None] * len(vocab)
        for token, index in vocab.items():
            tokens[index] = token
        tok = ST.Tokenizer(
            tokens,
            (tok_dir / "merges.txt").read_text(encoding="utf-8").split("\n"),
            json.loads((tok_dir / "token_type.json").read_text(encoding="utf-8")),
        )
        template = ChatTemplate(tok_dir / "chat_template.jinja")
        service = _LocalEncodeService(
            tok=tok,
            template=template,
            family="qwen4" if getattr(template, "_is_qwen4", False) else None,
            literals=literal_tags(getattr(tok, "control_tokens", ())),
            qwen4_dialect=qwen4_dialect,
            mark_think_literals=mark_think_literals,
            unmark_think_literals=unmark_think_literals,
        )
        meta_path = mirror / "run-meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            profile = meta.get("profile")
            if isinstance(profile, str) and _PROFILE_RE.match(profile):
                self._active_profile = profile
            self._strata_model = meta.get("model_name") or self.model
        return service

    def _ensure_encoder(self):
        if self._strata_service is None:
            self._strata_service = self._build_encoder()
        return self._strata_service

    def _single_chat_body(self, text: str, npredict: int, stream: bool,
                          seed: int | None = None) -> dict:
        body = {
            "model": self._strata_model or self.model,
            "messages": [{"role": "user", "content": text}],
            "max_tokens": npredict,
            "temperature": 0,
            "seed": seed if seed is not None else 42,
            "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if stream:
            body["stream"] = True
            body["stream_options"] = {"include_usage": True}
        else:
            body["stream"] = False
        return body

    def _count_tokens(self, text: str, npredict: int) -> int:
        service = self._ensure_encoder()
        payload = self._single_chat_body(text, npredict, stream=True)
        args = _openai_to_messages(payload)
        return len(service.encode_prompt(*args))

    def _stream_chat(self, body: dict, timeout: float) -> dict:
        conn, resp, t0 = self.client.open_stream(
            "POST", "/v1/chat/completions", body=body, auth=True, timeout=timeout,
        )
        content_parts: list[str] = []
        ttft = None
        usage: dict = {}
        timings: dict = {}
        chunks = 0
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
                if isinstance(event.get("usage"), dict) and event["usage"]:
                    usage = event["usage"]
                if isinstance(event.get("timings"), dict) and event["timings"]:
                    timings = event["timings"]
                for choice in event.get("choices") or []:
                    if not isinstance(choice, dict):
                        continue
                    delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
                    content = delta.get("content")
                    if isinstance(content, str) and content:
                        if ttft is None:
                            ttft = time.monotonic() - t0
                        content_parts.append(content)
                    elif ttft is None:
                        reasoning = delta.get("reasoning_content")
                        if isinstance(reasoning, str) and reasoning:
                            ttft = time.monotonic() - t0
                    if choice.get("finish_reason"):
                        terminated = True
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass
        return {
            "text": "".join(content_parts),
            "ttft_s": ttft,
            "client_wall_s": time.monotonic() - t0,
            "usage": usage,
            "timings": timings,
            "chunks": chunks,
            "terminated": terminated,
        }

    def preflight_single(self, suite_cfg: dict) -> None:
        # Build the tokenizer/template encoder before warmup so missing remote
        # source/run config fails fast (exit 1) without sending any request.
        self._ensure_encoder()

    def warmup_single(self) -> None:
        body = self._single_chat_body(WARMUP_TEXT, WARMUP_NPREDICT, stream=True)
        result = self._stream_chat(body, GEN_TIMEOUT)
        if result["chunks"] == 0:
            raise RuntimeError("warmup stream received no SSE data chunks")
        if not result["terminated"]:
            raise RuntimeError("warmup stream ended without finish_reason or [DONE]")

    def prepare_single_prompt(self, target: int, trial: int, trial_tag: str, seed: int,
                              npredict: int, prompt_mode: str, retrieval: str) -> PreparedPrompt:
        if prompt_mode != "text_exact":
            raise ValueError("strata single supports only prompt_mode=text_exact")
        if retrieval not in ("none", "codes"):
            raise ValueError(f"strata single unsupported retrieval: {retrieval!r}")
        self._ensure_encoder()

        def count(text: str) -> int:
            return self._count_tokens(text, npredict)

        # Cache buster. The service now runs with a host-RAM conversation cache
        # (--conversation-cache-mib 16384 + --prompt-cache 6), so a byte-identical
        # head could park and be reused, which would fake a fast prefill. Every
        # trial therefore gets a random nonce in the prompt head; fit_exact still
        # lands on exactly ``target`` tokens, so input length stays comparable.
        nonce = secrets.token_hex(4)
        text = prompts.build_exact_text(
            count, target, trial_tag=f"{trial_tag}-{nonce}", retrieval=retrieval)
        actual = count(text)
        if actual != target:
            raise RuntimeError(
                f"exact prompt encoding returned {actual} tokens, expected {target}"
            )
        return PreparedPrompt(
            prompt=text,
            prompt_tokens_sent=target,
            prompt_mode="text_exact",
            meta={"trial_tag": trial_tag, "retrieval": retrieval, "cache_buster": nonce},
        )

    def preflight_ref440257(self, suite_cfg: dict) -> None:
        # Same encoder readiness gate as single: missing remote source/config fails before requests.
        self._ensure_encoder()

    def count_text_tokens(self, text: str, npredict: int) -> int:
        if not isinstance(text, str):
            raise ValueError("strata count_text_tokens requires a text prompt")
        return self._count_tokens(text, npredict)

    def execute_single(self, prepared: PreparedPrompt, npredict: int,
                       timeout: float = SINGLE_TIMEOUT,
                       ignore_eos: bool = True) -> SingleFacts:
        # ignore_eos is accepted for interface parity with the other adapters; the
        # OpenAI chat endpoint stops on EOS naturally, so there is nothing to toggle.
        del ignore_eos
        body = self._single_chat_body(
            prepared.prompt, npredict, stream=True, seed=prepared.seed)
        result = self._stream_chat(body, timeout)
        if result["chunks"] == 0:
            raise RuntimeError("no SSE data chunks received")
        if not result["terminated"]:
            raise RuntimeError("stream ended without finish_reason or [DONE]")
        timings = result["timings"]
        usage = result["usage"]
        if not timings:
            raise RuntimeError("stream response missing timings")

        def t_int(key: str):
            value = timings.get(key)
            return value if _is_int(value) else None

        def t_num(key: str):
            value = timings.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return float(value)
            return None

        prompt_n = t_int("prompt_n")
        cache_n = t_int("cache_n")
        predicted_n = t_int("predicted_n")
        if predicted_n is None and _is_int(usage.get("completion_tokens")):
            predicted_n = usage["completion_tokens"]
        prefill_ms = t_num("prompt_ms")
        decode_ms = t_num("predicted_ms")
        missing = [
            name for name, value in (
                ("prompt_n", prompt_n), ("cache_n", cache_n), ("predicted_n", predicted_n),
                ("prompt_ms", prefill_ms), ("predicted_ms", decode_ms),
            ) if value is None
        ]
        if missing:
            raise RuntimeError("timings missing: " + ", ".join(missing))
        usage_prompt = usage.get("prompt_tokens")
        usage_completion = usage.get("completion_tokens")
        return SingleFacts(
            text=result["text"],
            prompt_tokens_sent=prepared.prompt_tokens_sent,
            prompt_n=prompt_n,
            cache_n=cache_n,
            no_cache_verified=(cache_n == 0 and prompt_n == prepared.prompt_tokens_sent),
            usage_prompt_tokens=usage_prompt if _is_int(usage_prompt) else None,
            predicted_n=predicted_n,
            usage_completion_tokens=usage_completion if _is_int(usage_completion) else None,
            prefill_ms=prefill_ms,
            decode_ms=decode_ms,
            client_wall_s=result["client_wall_s"],
            ttft_s=result["ttft_s"],
            draft_n=t_int("draft_n"),
            draft_n_accepted=t_int("draft_n_accepted"),
        )

    def single_engine_meta(self) -> dict:
        # Profile comes from the local tokenizer mirror (run-meta.json); no target-host paths.
        profile = self._active_profile
        meta = {}
        if profile:
            meta["profile"] = profile
            meta["speculative"] = "none" if profile == "nospec" else profile
        return meta
