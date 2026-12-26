"""Avalon (llama.cpp fork) adapter: OpenAI-compatible chat + native /completion."""
from __future__ import annotations

import json
import time

from .. import prompts
from .conformance import ConformanceMixin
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
    snippet,
)

COMPLETION_PROMPT_TOKENS = [108, 107, 109]
COMPLETION_NPREDICT = 8
WARMUP_PROMPT_TOKENS = [108, 107, 109, 110] * 8
WARMUP_NPREDICT = 16


class LlamacppAdapter(ConformanceMixin, BaseAdapter):
    name = "llamacpp"
    default_checks = ("health", "auth", "models", "chat", "chat_stream", "props", "completion")
    conformance_checks = ("large_payload_multiturn", "multimodal_image")

    single_prompt_modes = ("token_ids",)
    single_retrieval_modes = ("none",)
    single_no_cache_method = "cache_prompt_false+random_token_ids"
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

    # ref440257 suite (SPEC §6.3): /apply-template (thinking off) + /tokenize -> token ids
    ref440257_prompt_modes = ("text_exact",)
    ref440257_no_cache_method = "cache_prompt_false+apply_template_tokenize"
    ref440257_metric_source = dict(single_metric_source)

    # quality suite (SPEC §6.7): same text_exact encoding, early EOS allowed
    quality_prompt_modes = ("text_exact",)
    quality_no_cache_method = "cache_prompt_false+apply_template_tokenize"
    quality_metric_source = dict(single_metric_source)

    # concurrency suite (SPEC §6.4): token ids + native /completion SSE, timings per stream
    concurrency_prompt_modes = ("token_ids",)
    concurrency_no_cache_method = "cache_prompt_false+random_token_ids"
    concurrency_metric_source = {
        "prefill_tok_s": "timings",
        "decode_tok_s": "timings",
        "decode_step_tok_s": "timings",
        "e2e_tok_s": "client",
        "ttft_s": "client",
        "client_wall_s": "client",
        "draft_accept_rate": "timings",
        "mean_accept_len": "timings",
        "aggregate_tok_s": "client",
        "aggregate_prefill_tok_s": "client",
        "per_stream_tok_s": "derived",
        "latency_mean_s": "client",
        "latency_max_s": "client",
    }

    def check_completion(self) -> CheckOutcome:
        """Native POST /completion with a tiny token-id prompt (the path benchmarked by single)."""
        name = "completion"
        bad = self._require_key(name)
        if bad:
            return bad
        body = {
            "prompt": COMPLETION_PROMPT_TOKENS,
            "n_predict": COMPLETION_NPREDICT,
            "cache_prompt": False,
            "temperature": 0.0,
            "seed": 42,
            "ignore_eos": True,
            "stream": False,
        }
        resp = self.client.request("POST", "/completion", body=body, auth=True, timeout=GEN_TIMEOUT)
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
        predicted = data.get("tokens_predicted")
        content = data.get("content")
        if not _is_int(predicted) or predicted < 1:
            return fail(name, "tokens_predicted missing or 0")
        if not isinstance(content, str) or not content.strip():
            return fail(name, "empty completion content")
        fields = {
            "client_wall_s": round(resp.elapsed_s, 3),
            "predicted_n": predicted,
            "npredict": COMPLETION_NPREDICT,
        }
        timings = data.get("timings")
        if isinstance(timings, dict) and _is_int(timings.get("prompt_n")) and timings["prompt_n"] >= 0:
            fields["prompt_n"] = timings["prompt_n"]
        return CheckOutcome(name, True, None, fields)

    # ------------------------------------------------------------------ single-stream
    @staticmethod
    def _extract_vocab(data) -> int | None:
        if not isinstance(data, dict):
            return None
        dgs = data.get("default_generation_settings")
        dgs = dgs if isinstance(dgs, dict) else {}
        params = dgs.get("params")
        params = params if isinstance(params, dict) else {}
        for src in (data, dgs, params):
            for key in ("n_vocab", "vocab_size"):
                val = src.get(key)
                if _is_int(val) and val > 0:
                    return val
        return None

    def _vocab_size(self) -> int:
        cached = getattr(self, "_cached_vocab", None)
        if cached is not None:
            return cached
        vmax = prompts.DEFAULT_VOCAB_SIZE
        try:
            resp = self.client.request("GET", "/props", auth=True, timeout=SIMPLE_TIMEOUT)
            if resp.status == 200:
                found = self._extract_vocab(resp.json())
                if found:
                    vmax = found
        except Exception:  # noqa: BLE001 - fall back to the model default; request path reports errors
            pass
        self._cached_vocab = vmax
        return vmax

    def warmup_single(self) -> None:
        body = {
            "prompt": WARMUP_PROMPT_TOKENS,
            "n_predict": WARMUP_NPREDICT,
            "cache_prompt": False,
            "temperature": 0.0,
            "seed": 42,
            "ignore_eos": True,
            "stream": False,
        }
        resp = self.client.request("POST", "/completion", body=body, auth=True, timeout=GEN_TIMEOUT)
        if resp.status != 200:
            raise RuntimeError(
                f"warmup /completion HTTP {resp.status}: {snippet(resp.text()) or '(empty body)'}"
            )
        try:
            data = resp.json()
        except ValueError as exc:
            raise RuntimeError(f"warmup /completion invalid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise RuntimeError("warmup /completion response is not a JSON object")
        if data.get("error"):
            raise RuntimeError(
                "warmup /completion server error: "
                + snippet(json.dumps(data["error"], ensure_ascii=False))
            )
        predicted = data.get("tokens_predicted")
        if not _is_int(predicted) or predicted < 1:
            raise RuntimeError("warmup /completion returned tokens_predicted missing or 0")

    def preflight_concurrency(self, suite_cfg: dict) -> dict:
        """Read the running server's slot count from /props and require config/runtime agreement."""
        resp = self.client.request("GET", "/props", auth=True, timeout=SIMPLE_TIMEOUT)
        if resp.status != 200:
            raise RuntimeError(f"GET /props HTTP {resp.status} (body {len(resp.text())} bytes)")
        try:
            data = resp.json()
        except ValueError as exc:
            raise RuntimeError(f"GET /props invalid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise RuntimeError("GET /props response is not a JSON object")
        slots = data.get("total_slots")
        if not _is_int(slots) or slots < 1:
            raise RuntimeError("Avalon /props missing positive integer total_slots")
        configured = self.config["limits"]["max_streams"]
        if not _is_int(configured) or configured < 1:
            raise RuntimeError("limits.max_streams must be a positive integer")
        if slots != configured:
            raise RuntimeError(
                f"Avalon runtime total_slots={slots} (/props) does not match "
                f"limits.max_streams={configured} (eval.json); redeploy/restart Avalon "
                "with the current parallel_slots so config/eval.json is synced before testing"
            )
        return {"max_streams": slots, "source": "props"}

    # ------------------------------------------------------------------ ref440257 (text_exact)
    def _encode_text(self, text: str) -> list[int]:
        """Render the chat template with thinking off, then tokenize the rendered prompt.

        Avalon's /tokenize only accepts ``{"content": str}``; chat-style ``messages``
        are silently ignored and return an empty token list, so the template must be
        rendered explicitly via /apply-template first.
        """
        if not isinstance(text, str) or not text:
            raise RuntimeError("ref440257 requires a non-empty text prompt")
        tpl_resp = self.client.request(
            "POST", "/apply-template",
            body={
                "messages": [{"role": "user", "content": text}],
                "add_generation_prompt": True,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            auth=True, timeout=SIMPLE_TIMEOUT,
        )
        if tpl_resp.status != 200:
            raise RuntimeError(
                f"POST /apply-template HTTP {tpl_resp.status}: "
                + (snippet(tpl_resp.text()) or "(empty body)")
            )
        try:
            tpl_data = tpl_resp.json()
        except ValueError as exc:
            raise RuntimeError(f"POST /apply-template invalid JSON: {exc}") from exc
        if not isinstance(tpl_data, dict) or not isinstance(tpl_data.get("prompt"), str) \
                or not tpl_data["prompt"]:
            raise RuntimeError("POST /apply-template missing non-empty string 'prompt'")
        rendered = tpl_data["prompt"]

        tok_resp = self.client.request(
            "POST", "/tokenize",
            body={"content": rendered, "add_special": False},
            auth=True, timeout=SIMPLE_TIMEOUT,
        )
        if tok_resp.status != 200:
            raise RuntimeError(
                f"POST /tokenize HTTP {tok_resp.status}: "
                + (snippet(tok_resp.text()) or "(empty body)")
            )
        try:
            tok_data = tok_resp.json()
        except ValueError as exc:
            raise RuntimeError(f"POST /tokenize invalid JSON: {exc}") from exc
        tokens = tok_data.get("tokens") if isinstance(tok_data, dict) else None
        if not isinstance(tokens, list) or not tokens or not all(_is_int(t) for t in tokens):
            raise RuntimeError("POST /tokenize missing non-empty integer 'tokens' array")
        return list(tokens)

    def preflight_ref440257(self, suite_cfg: dict) -> None:
        """Verify /props chat_template and a minimal apply-template + tokenize round-trip."""
        bad = self._require_key("ref440257")
        if bad:
            raise RuntimeError(bad.error)
        resp = self.client.request("GET", "/props", auth=True, timeout=SIMPLE_TIMEOUT)
        if resp.status != 200:
            raise RuntimeError(f"GET /props HTTP {resp.status} (body {len(resp.text())} bytes)")
        try:
            data = resp.json()
        except ValueError as exc:
            raise RuntimeError(f"GET /props invalid JSON: {exc}") from exc
        if not isinstance(data, dict) or not isinstance(data.get("chat_template"), str) \
                or not data["chat_template"].strip():
            raise RuntimeError("Avalon /props missing chat_template (requires --jinja)")
        tokens = self._encode_text("Hello")
        if len(tokens) < 1:
            raise RuntimeError("Avalon /apply-template + /tokenize returned zero tokens")

    def count_text_tokens(self, text: str, npredict: int) -> int:
        return len(self._encode_text(text))

    def prepare_text_prompt(self, text: str, npredict: int,
                            expected_tokens: int | None = None) -> PreparedPrompt:
        tokens = self._encode_text(text)
        if expected_tokens is not None and len(tokens) != expected_tokens:
            raise RuntimeError(
                f"exact text encoding returned {len(tokens)} tokens, expected {expected_tokens}"
            )
        return PreparedPrompt(
            prompt=tokens,
            prompt_tokens_sent=len(tokens),
            prompt_mode="text_exact",
            meta={"encoding": "apply_template_thinking_off+tokenize"},
        )

    def execute_ref_prompt(self, prepared: PreparedPrompt, npredict: int,
                           timeout: float = SINGLE_TIMEOUT) -> SingleFacts:
        return self.execute_single(prepared, npredict, timeout=timeout)

    def prepare_single_prompt(self, target: int, trial: int, trial_tag: str, seed: int,
                              npredict: int, prompt_mode: str, retrieval: str) -> PreparedPrompt:
        if prompt_mode != "token_ids" or retrieval != "none":
            raise ValueError("llamacpp single supports only prompt_mode=token_ids and retrieval=none")
        vmax = self._vocab_size()
        tokens = prompts.random_token_ids(target, seed, vmax)
        return PreparedPrompt(
            prompt=tokens,
            prompt_tokens_sent=len(tokens),
            prompt_mode=prompt_mode,
            meta={"vocab_size": vmax},
        )

    def execute_single(self, prepared: PreparedPrompt, npredict: int,
                       timeout: float = SINGLE_TIMEOUT,
                       ignore_eos: bool = True) -> SingleFacts:
        body = {
            "prompt": prepared.prompt,
            "n_predict": npredict,
            "cache_prompt": False,
            "temperature": 0.0,
            "seed": prepared.seed if prepared.seed is not None else 42,
            "ignore_eos": bool(ignore_eos),
            "stream": True,
        }
        conn, resp, t0 = self.client.open_stream(
            "POST", "/completion", body=body, auth=True, timeout=timeout,
        )
        chunks = 0
        ttft = None
        text_parts: list[str] = []
        final = None
        slot_id = None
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
                    continue  # blank line or SSE ping comment
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if not payload:
                    continue
                if payload == "[DONE]":
                    break  # native /completion does not send [DONE]; tolerate if present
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
                raw_slot = event.get("id_slot")
                if isinstance(raw_slot, (int, str)) and not isinstance(raw_slot, bool):
                    slot_id = raw_slot
                content = event.get("content")
                if event.get("stop") is True:
                    final = event
                    if isinstance(content, str) and content:
                        if ttft is None:
                            ttft = time.monotonic() - t0
                        text_parts.append(content)
                    break
                if isinstance(content, str) and content:
                    if ttft is None:
                        ttft = time.monotonic() - t0
                    text_parts.append(content)
                elif ttft is None:
                    token_list = event.get("tokens")
                    predicted = event.get("tokens_predicted")
                    if (isinstance(token_list, list) and token_list) or (
                        _is_int(predicted) and predicted >= 1
                    ):
                        ttft = time.monotonic() - t0
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass
        wall = time.monotonic() - t0
        if chunks == 0:
            raise RuntimeError("no SSE data chunks received")
        if final is None:
            raise RuntimeError("stream ended without final stop=true chunk")
        timings = final.get("timings")
        if not isinstance(timings, dict):
            raise RuntimeError("final chunk missing timings")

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
        if cache_n is None and _is_int(final.get("tokens_cached")):
            cache_n = final["tokens_cached"]
        predicted_n = t_int("predicted_n")
        if predicted_n is None and _is_int(final.get("tokens_predicted")):
            predicted_n = final["tokens_predicted"]
        prefill_ms = t_num("prompt_ms")
        decode_ms = t_num("predicted_ms")
        missing = [
            name for name, value in (
                ("prompt_n", prompt_n), ("cache_n", cache_n), ("predicted_n", predicted_n),
                ("prompt_ms", prefill_ms), ("predicted_ms", decode_ms),
            ) if value is None
        ]
        if missing:
            raise RuntimeError("final timings missing: " + ", ".join(missing))
        usage_prompt = final.get("tokens_evaluated")
        usage_completion = final.get("tokens_predicted")
        return SingleFacts(
            text="".join(text_parts),
            prompt_tokens_sent=prepared.prompt_tokens_sent,
            prompt_n=prompt_n,
            cache_n=cache_n,
            no_cache_verified=(cache_n == 0),
            usage_prompt_tokens=usage_prompt if _is_int(usage_prompt) else None,
            predicted_n=predicted_n,
            usage_completion_tokens=usage_completion if _is_int(usage_completion) else None,
            prefill_ms=prefill_ms,
            decode_ms=decode_ms,
            client_wall_s=wall,
            ttft_s=ttft,
            draft_n=t_int("draft_n"),
            draft_n_accepted=t_int("draft_n_accepted"),
            extra={"slot_id": slot_id},
        )
