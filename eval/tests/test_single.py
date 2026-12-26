"""Offline tests for the single suite (streaming Avalon/Strata/vLLM protocols).

Run from the repo root:
    python -m unittest discover -s eval/tests -t . -p "test_*.py" -v
"""
from __future__ import annotations

import contextlib
import copy
import json
import re
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.harness import metrics, prompts, sampler as sampler_module, schema_check  # noqa: E402
from eval.harness.adapters import create_adapter  # noqa: E402
from eval.harness.adapters import strata as strata_module  # noqa: E402
from eval.harness.cli import main as cli_main  # noqa: E402
from eval.harness.engine_config import load_engine_config  # noqa: E402
from eval.harness.http_client import HttpClient  # noqa: E402
from eval.harness.result import write_result  # noqa: E402
from eval.harness.suites import single  # noqa: E402

WARMUP_TEXT = "Explain in one short sentence how a refrigerator works."
PREFILL_S = 0.25
DECODE_S = 0.5


def load_repo_config(engine: str) -> dict:
    return load_engine_config(REPO_ROOT / engine / "config" / "eval.json")


def make_single_state() -> dict:
    return {
        "key": "test-key",
        "lock": threading.Lock(),
        "requests": [],
        "warmup_fail": False,
        "vllm_token_codes": {},
        "avalon_token_codes": {},
        "metrics_fail": False,
        "props": {"n_ctx": 262144, "total_slots": 2, "n_vocab": 151936,
                  "chat_template": "{{ messages }}"},
        "metrics": {
            "prefill_count": 0.0, "prefill_sum": 0.0,
            "decode_count": 0.0, "decode_sum": 0.0, "kv_sum": 0.0,
            "draft_steps": 0.0, "draft_tokens": 0.0, "accepted": 0.0,
        },
        "avalon": {
            "mode": "ok",
            "cache_n": 0,
            "prompt_ms": 100.0,
            "predicted_ms": 500.0,
            "draft_n": 8,
            "draft_n_accepted": 4,
            "include_draft": True,
            "prompt_override": None,
            "output_override": None,
            "omit_niah_code": False,
            "apply_template_fail": False,
            "tokenize_fail": False,
        },
        "vllm": {
            "mode": "ok",
            "cached_tokens": 0,
            "include_cached_details": True,
            "kv_computed_override": None,
            "kv_mismatch": False,
            "prompt_override": None,
            "completion_override": None,
            "prefill_s": PREFILL_S,
            "decode_s": DECODE_S,
            "spec": True,
            "draft_steps": 4,
            "draft_tokens": 8,
            "accepted": 3,
            "contamination": False,
            "metrics_delay_s": 0.0,
            "omit_niah_code": False,
        },
        "strata": {
            "mode": "ok",
            "cache_n": 0,
            "prompt_ms": 120.0,
            "predicted_ms": 600.0,
            "draft": True,
            "draft_n": 12,
            "draft_n_accepted": 6,
            "prompt_override": None,
            "output_override": None,
        },
    }


def _record(state: dict, method: str, path: str, body=None) -> None:
    with state["lock"]:
        state["requests"].append({"method": method, "path": path, "body": body})


def _add_vllm_metrics(state: dict, *, prefill_s: float, decode_s: float, kv_tokens: int,
                      count: int = 1, spec: bool = True,
                      draft_steps: int = 0, draft_tokens: int = 0, accepted: int = 0) -> None:
    with state["lock"]:
        m = state["metrics"]
        m["prefill_count"] += count
        m["prefill_sum"] += prefill_s * count
        m["decode_count"] += count
        m["decode_sum"] += decode_s * count
        m["kv_sum"] += kv_tokens * count
        if spec:
            m["draft_steps"] += draft_steps
            m["draft_tokens"] += draft_tokens
            m["accepted"] += accepted


def _schedule_vllm_metrics(state: dict, delay: float, **kwargs) -> None:
    if delay and delay > 0:
        timer = threading.Timer(delay, _add_vllm_metrics, args=(state,), kwargs=kwargs)
        timer.daemon = True
        timer.start()
    else:
        _add_vllm_metrics(state, **kwargs)


def _metrics_text(state: dict) -> str:
    if state.get("metrics_omit_vllm"):
        return "# no vllm request metrics here\n"
    with state["lock"]:
        m = dict(state["metrics"])
    lines = [
        "# HELP vllm:request_prefill_time_seconds Histogram of prefill time.",
        "# TYPE vllm:request_prefill_time_seconds histogram",
        f'vllm:request_prefill_time_seconds_count{{engine="0",model_name="test"}} {m["prefill_count"]:.1f}',
        f'vllm:request_prefill_time_seconds_sum{{engine="0",model_name="test"}} {m["prefill_sum"]:.9f}',
        f'vllm:request_decode_time_seconds_count{{engine="0",model_name="test"}} {m["decode_count"]:.1f}',
        f'vllm:request_decode_time_seconds_sum{{engine="0",model_name="test"}} {m["decode_sum"]:.9f}',
        f'vllm:request_prefill_kv_computed_tokens_sum{{engine="0",model_name="test"}} {m["kv_sum"]:.1f}',
    ]
    if state["vllm"].get("spec", True):
        lines.extend([
            f'vllm:spec_decode_num_drafts_total{{engine="0",model_name="test"}} {m["draft_steps"]:.1f}',
            f'vllm:spec_decode_num_draft_tokens_total{{engine="0",model_name="test"}} {m["draft_tokens"]:.1f}',
            f'vllm:spec_decode_num_accepted_tokens_total{{engine="0",model_name="test"}} {m["accepted"]:.1f}',
        ])
    return "\n".join(lines) + "\n"


class SingleFakeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, fmt, *args):  # noqa: A003
        pass

    @property
    def state(self) -> dict:
        return self.server.state

    def _authorized(self) -> bool:
        return self.headers.get("Authorization") == "Bearer " + self.state["key"]

    def _send_json(self, status: int, obj: dict) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _start_sse(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

    def _sse(self, obj: dict) -> None:
        self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
        self.wfile.flush()

    def do_GET(self):  # noqa: N802
        path = self.path.split("?", 1)[0]
        st = self.state
        _record(st, "GET", path)
        if path == "/props":
            if not self._authorized():
                self._send_json(401, {"error": "Unauthorized"})
                return
            self._send_json(200, st["props"])
        elif path == "/version":
            self._send_json(200, {"version": "0.35.0+rocm101"})
        elif path in ("/metrics", "/custom-metrics"):
            if path == "/custom-metrics" and not st.get("allow_custom_metrics"):
                self._send_json(404, {"error": {"message": "not found"}})
                return
            if st.get("metrics_fail"):
                body = b"SECRET-BODY-TEXT"
                self.send_response(500)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            body = _metrics_text(st).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self._send_json(404, {"error": {"message": "not found"}})

    def do_POST(self):  # noqa: N802
        path = self.path.split("?", 1)[0]
        st = self.state
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length) if length else b""
        try:
            body = json.loads(raw.decode("utf-8")) if raw else {}
        except ValueError:
            body = {}
        _record(st, "POST", path, body)
        if path not in ("/completion", "/v1/completions", "/v1/chat/completions",
                        "/tokenize", "/apply-template"):
            self._send_json(404, {"error": {"message": "not found"}})
            return
        if not self._authorized():
            self._send_json(401, {"error": "Unauthorized"})
            return
        if path == "/completion":
            self._avalon(body)
        elif path == "/v1/completions":
            self._vllm(body)
        elif path == "/apply-template":
            self._avalon_apply_template(body)
        elif path == "/tokenize":
            if isinstance(body.get("content"), str):
                self._avalon_tokenize(body)
            else:
                self._vllm_tokenize(body)
        else:
            self._strata(body)

    # ------------------------------------------------------------------ Avalon /apply-template & /tokenize
    def _avalon_apply_template(self, body: dict) -> None:
        st = self.state
        if st["avalon"].get("apply_template_fail"):
            self._send_json(500, {"error": {"message": "template boom"}})
            return
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages or not isinstance(messages[0], dict):
            self._send_json(400, {"error": {"message": "messages required"}})
            return
        text = messages[0].get("content")
        if not isinstance(text, str):
            self._send_json(400, {"error": {"message": "content must be a string"}})
            return
        off = (body.get("chat_template_kwargs") or {}).get("enable_thinking") is False
        reasoning = "Reasoning effort is set to off." if off else "Reasoning effort is set to high."
        prompt = f"<|im_start|>system\n{reasoning}<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n"
        if body.get("add_generation_prompt") is True:
            prompt += "<|im_start|>assistant\n"
            if off:
                prompt += "<think>\n</think>\n"
        self._send_json(200, {"prompt": prompt})

    def _avalon_tokenize(self, body: dict) -> None:
        st = self.state
        if st["avalon"].get("tokenize_fail"):
            self._send_json(500, {"error": {"message": "tokenize boom"}})
            return
        text = body["content"]
        count = len(text)
        if count < 2:
            tokens = list(range(count))
        else:
            sig = 1
            for byte in text.encode("utf-8"):
                sig = (sig * 131 + byte) & 0x7FFFFFFF
            tokens = [count, sig] + [0] * (count - 2)
            match = re.search(r"RDNA3-W7900D-[A-Za-z0-9_-]+", text)
            with st["lock"]:
                st.setdefault("avalon_token_codes", {})[(count, sig)] = (
                    match.group(0) if match else ""
                )
        self._send_json(200, {"count": count, "tokens": tokens})

    # ------------------------------------------------------------------ vLLM /tokenize
    def _vllm_tokenize(self, body: dict) -> None:
        st = self.state
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages or not isinstance(messages[0], dict):
            self._send_json(400, {"error": {"message": "messages required"}})
            return
        text = messages[0].get("content")
        if not isinstance(text, str):
            self._send_json(400, {"error": {"message": "content must be a string"}})
            return
        count = len(text)
        if count < 2:
            tokens = list(range(count))
        else:
            sig = 1
            for byte in text.encode("utf-8"):
                sig = (sig * 131 + byte) & 0x7FFFFFFF
            tokens = [count, sig] + [0] * (count - 2)
            match = re.search(r"RDNA3-W7900D-[A-Za-z0-9_-]+", text)
            with st["lock"]:
                st.setdefault("vllm_token_codes", {})[(count, sig)] = (
                    match.group(0) if match else ""
                )
        self._send_json(200, {
            "count": count,
            "max_model_len": 307200,
            "tokens": tokens,
        })

    # ------------------------------------------------------------------ Avalon native /completion
    def _avalon(self, body: dict) -> None:
        st = self.state
        cfg = st["avalon"]
        if body.get("stream") is not True:
            if st["warmup_fail"]:
                self._send_json(500, {"error": {"message": "warmup boom"}})
                return
            self._send_json(200, {
                "content": "warm", "tokens_predicted": 16, "tokens_evaluated": 32,
                "timings": {"prompt_n": 32, "cache_n": 0, "prompt_ms": 10.0,
                            "predicted_n": 16, "predicted_ms": 50.0},
            })
            return
        mode = cfg["mode"]
        if mode == "http_error":
            self._send_json(500, {"error": {"message": "avalon boom"}})
            return
        if mode == "non_sse":
            self._send_json(200, {"content": "SECRET-BODY-TEXT"})
            return
        self._start_sse()
        time.sleep(0.01)
        if mode == "error_event":
            self._sse({"error": {"message": "stream boom"}})
            return
        prompt = body.get("prompt")
        n_prompt = len(prompt) if isinstance(prompt, list) else 0
        pn = cfg["prompt_override"] if cfg["prompt_override"] is not None else n_prompt
        npredict = int(body.get("n_predict") or 0)
        pred = cfg["output_override"] if cfg["output_override"] is not None else npredict
        code = ""
        if isinstance(prompt, list) and len(prompt) >= 2:
            with st["lock"]:
                code = st.get("avalon_token_codes", {}).get((len(prompt), prompt[1]), "")
        if cfg.get("omit_niah_code"):
            code = ""
        first_text = f"Verification code: {code}. " if code else "tok1"
        self.wfile.write(b":\n\n")  # SSE keep-alive ping comment
        self.wfile.flush()
        for step in range(1, 5):
            self._sse({
                "index": 0, "content": first_text if step == 1 else f"tok{step}",
                "tokens": [11 + step], "stop": False,
                "id_slot": 0, "tokens_predicted": step, "tokens_evaluated": pn,
            })
        if mode == "no_final":
            return
        final = {
            "index": 0, "content": {}, "tokens": [], "stop": True, "id_slot": 0,
            "tokens_predicted": pred, "tokens_evaluated": pn, "tokens_cached": cfg["cache_n"],
        }
        if mode != "missing_timings":
            timings = {
                "prompt_n": pn, "cache_n": cfg["cache_n"],
                "prompt_ms": cfg["prompt_ms"], "predicted_n": pred, "predicted_ms": cfg["predicted_ms"],
            }
            if cfg["include_draft"]:
                timings["draft_n"] = cfg["draft_n"]
                timings["draft_n_accepted"] = cfg["draft_n_accepted"]
            final["timings"] = timings
        self._sse(final)
        # native /completion stream ends without [DONE]

    # ------------------------------------------------------------------ vLLM /v1/completions
    def _vllm(self, body: dict) -> None:
        st = self.state
        cfg = st["vllm"]
        spec = bool(cfg.get("spec", True))
        if body.get("stream") is not True:
            if st["warmup_fail"]:
                self._send_json(500, {"error": {"message": "warmup boom"}})
                return
            prompt = body.get("prompt") if isinstance(body.get("prompt"), list) else []
            _schedule_vllm_metrics(
                st, cfg.get("metrics_delay_s", 0.0),
                prefill_s=0.05, decode_s=0.1, kv_tokens=len(prompt), spec=spec,
                draft_steps=1, draft_tokens=2, accepted=1,
            )
            self._send_json(200, {
                "choices": [{"text": "warm", "finish_reason": "length"}],
                "usage": {"prompt_tokens": len(prompt), "completion_tokens": 16},
            })
            return
        mode = cfg["mode"]
        if mode == "http_error":
            self._send_json(500, {"error": {"message": "vllm boom"}})
            return
        if mode == "non_sse":
            self._send_json(200, {"choices": [{"text": "SECRET-BODY-TEXT"}]})
            return
        prompt = body.get("prompt") if isinstance(body.get("prompt"), list) else []
        pn = cfg["prompt_override"] if cfg["prompt_override"] is not None else len(prompt)
        npredict = int(body.get("max_tokens") or 0)
        comp = cfg["completion_override"] if cfg["completion_override"] is not None else npredict
        cached = cfg["cached_tokens"]
        if cfg["kv_computed_override"] is not None:
            kv_tokens = cfg["kv_computed_override"]
        elif cfg["kv_mismatch"]:
            kv_tokens = max(pn - 10, 0)
        else:
            kv_tokens = max(pn - cached, 0)
        count = 2 if cfg.get("contamination") else 1
        _schedule_vllm_metrics(
            st, cfg.get("metrics_delay_s", 0.0),
            prefill_s=cfg["prefill_s"], decode_s=cfg["decode_s"], kv_tokens=kv_tokens,
            count=count, spec=spec, draft_steps=cfg["draft_steps"],
            draft_tokens=cfg["draft_tokens"], accepted=cfg["accepted"],
        )
        code = ""
        if isinstance(prompt, list) and len(prompt) >= 2:
            with st["lock"]:
                code = st.get("vllm_token_codes", {}).get((len(prompt), prompt[1]), "")
        if cfg.get("omit_niah_code"):
            code = ""
        first_text = f"Verification code: {code}." if code else "Hello"
        self._start_sse()
        time.sleep(0.01)
        self._sse({"id": "cmpl-1", "object": "text_completion",
                   "choices": [{"index": 0, "text": first_text, "finish_reason": None}]})
        self._sse({"id": "cmpl-1", "object": "text_completion",
                   "choices": [{"index": 0, "text": " world", "finish_reason": None}]})
        if mode != "no_terminate":
            self._sse({"id": "cmpl-1", "object": "text_completion",
                       "choices": [{"index": 0, "text": "", "finish_reason": "length"}]})
            if mode != "no_usage":
                usage = {"prompt_tokens": pn, "completion_tokens": comp, "total_tokens": pn + comp}
                if cfg.get("include_cached_details", True):
                    usage["prompt_tokens_details"] = {"cached_tokens": cached}
                self._sse({"id": "cmpl-1", "object": "text_completion", "choices": [], "usage": usage})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    # ------------------------------------------------------------------ Strata /v1/chat/completions
    def _strata(self, body: dict) -> None:
        st = self.state
        cfg = st["strata"]
        messages = body.get("messages") or []
        text = messages[0].get("content", "") if messages and isinstance(messages[0], dict) else ""
        is_warmup = isinstance(text, str) and text.startswith("Explain in one short sentence")
        if is_warmup and st["warmup_fail"]:
            self._send_json(500, {"error": {"message": "warmup boom"}})
            return
        mode = "ok" if is_warmup else cfg["mode"]
        if mode == "http_error":
            self._send_json(500, {"error": {"message": "strata boom"}})
            return
        if mode == "non_sse":
            self._send_json(200, {"choices": [{"message": {"content": "SECRET-BODY-TEXT"}}]})
            return
        pn = cfg["prompt_override"] if cfg["prompt_override"] is not None else len(text)
        npredict = int(body.get("max_tokens") or 0)
        pred = cfg["output_override"] if cfg["output_override"] is not None else npredict
        niah_match = re.search(r"RDNA3-W7900D-[A-Za-z0-9_-]+", text or "")
        if is_warmup:
            first_part, second_part = "Warm", "."
        elif mode == "missing_codes":
            first_part, second_part = "Inventory guide without the ids.", " Done."
        elif niah_match and not cfg.get("omit_niah_code"):
            first_part = f"Verification code: {niah_match.group(0)}. "
            second_part = "Document summary."
        else:
            first_part = "Batch ids (first, middle, last): ALPHA-7391 BRAVO-2846 CHARLIE-6158. "
            second_part = "Inventory guide."
        self._start_sse()
        time.sleep(0.01)
        self._sse({"choices": [{"index": 0, "delta": {"role": "assistant", "content": first_part},
                                "finish_reason": None}]})
        self._sse({"choices": [{"index": 0, "delta": {"content": second_part},
                                "finish_reason": None}]})
        if mode == "no_terminate":
            return
        final = {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}
        if mode != "missing_timings":
            timings = {
                "prompt_n": pn, "cache_n": cfg["cache_n"],
                "prompt_ms": cfg["prompt_ms"], "predicted_n": pred, "predicted_ms": cfg["predicted_ms"],
            }
            if cfg.get("draft"):
                timings["draft_n"] = cfg["draft_n"]
                timings["draft_n_accepted"] = cfg["draft_n_accepted"]
            final["timings"] = timings
        final["usage"] = {"prompt_tokens": pn, "completion_tokens": pred,
                          "total_tokens": pn + pred}
        self._sse(final)
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class SingleFakeServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, state: dict):
        super().__init__(("127.0.0.1", 0), SingleFakeHandler)
        self.state = state


class SingleFakeServerContext:
    def __init__(self, state: dict):
        self.state = state
        self.server = SingleFakeServer(state)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


class FakeStrataService:
    def encode_prompt(self, *args):
        # patched _openai_to_messages returns ("messages", text); count 1 token per char
        text = args[1] if len(args) > 1 else ""
        return list(range(len(text)))


@contextlib.contextmanager
def fake_strata_encoder():
    def fake_build(self):
        self._active_profile = "dflash2"
        self._strata_model = self.model
        return FakeStrataService()

    with mock.patch.object(
        strata_module, "_openai_to_messages",
        lambda payload: ("messages", payload["messages"][0]["content"]),
    ), mock.patch.object(strata_module.StrataAdapter, "_build_encoder", fake_build):
        yield


class SingleTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tmpdir = Path(self.tmp.name)
        self.key_file = self.tmpdir / "api-key"
        self.key_file.write_text("test-key\n", encoding="utf-8")

    def config_for(self, engine: str, base_url: str, cases: list[dict], *,
                   npredict: int = 8, repeats: int = 1, warmup: bool | None = None,
                   key_file_path: str | None = None, **single_overrides) -> dict:
        cfg = copy.deepcopy(load_repo_config(engine))
        cfg["endpoint"]["base_url"] = base_url
        cfg["endpoint"]["api_key_file"] = str(
            key_file_path if key_file_path is not None else self.key_file
        )
        if warmup is not None:
            cfg["warmup"] = warmup
        cfg["suites"]["single"]["cases"] = cases
        cfg["suites"]["single"]["npredict"] = npredict
        cfg["suites"]["single"]["repeats"] = repeats
        cfg["suites"]["single"].update(single_overrides)
        return cfg

    def run_and_validate(self, cfg: dict, engine: str, tag: str = "single"):
        run_id = f"{engine}/20261224-0000-{tag}"
        summary, rows = single.run_single(cfg, run_id, tag)
        out_dir = self.tmpdir / f"out-{time.monotonic_ns()}"
        write_result(out_dir, summary, rows)
        summary_text = (out_dir / "summary.json").read_text(encoding="utf-8")
        rows_text = (out_dir / "requests.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("test-key", summary_text)
        self.assertNotIn("test-key", rows_text)
        written_summary = json.loads(summary_text)
        summary_schema = schema_check.load_schema("summary.schema.json")
        request_schema = schema_check.load_schema("request.schema.json")
        self.assertEqual(schema_check.validate(written_summary, summary_schema), [])
        lines = [json.loads(line) for line in rows_text.splitlines()]
        self.assertEqual(len(lines), len(rows))
        for i, row in enumerate(lines):
            self.assertEqual(schema_check.validate(row, request_schema, path=f"$[{i}]"), [])
        return summary, rows, out_dir


class SingleAvalonTests(SingleTestBase):
    def test_avalon_streaming_single_passes_and_records_metrics(self):
        state = make_single_state()
        cases = [{"name": "small", "tokens": 64, "repeats": 2}]
        with SingleFakeServerContext(state) as srv:
            cfg = self.config_for("engine-llamaccp-avalon", srv.base_url, cases, npredict=8)
            summary, rows, _ = self.run_and_validate(cfg, "engine-llamaccp-avalon")
        self.assertTrue(summary["checks"]["passed"], summary["checks"]["failed"])
        self.assertEqual(summary["checks"]["failed"], [])
        self.assertEqual(summary["protocol"]["prompt_mode"], "token_ids")
        self.assertTrue(summary["protocol"]["warmup"])
        self.assertEqual(summary["protocol"]["no_cache"]["method"],
                         "cache_prompt_false+random_token_ids")
        self.assertTrue(summary["protocol"]["no_cache"]["verified"])
        self.assertEqual(summary["protocol"]["metric_source"]["prefill_tok_s"], "timings")
        self.assertEqual(summary["protocol"]["metric_source"]["ttft_s"], "client")
        engine_meta = summary["run"]["engine"]
        self.assertEqual(engine_meta["max_context"], 393216)
        self.assertEqual(engine_meta["quant"], "IQ4K")
        self.assertEqual(engine_meta["kv_dtype"], "q8_0/q4_0")
        self.assertEqual(engine_meta["speculative"], "draft-mtp-4")
        # profile / baseline 来自活动基线 overlay，不写死某个基线的字面值
        self.assertEqual(engine_meta["profile"], cfg["engine_meta"]["profile"])
        self.assertEqual(engine_meta["baseline"], cfg["_provenance"]["baseline"])
        self.assertIn("#baselines/", engine_meta["config_ref"])
        case_summary = summary["cases"][0]
        self.assertEqual(case_summary["case"], "small")
        self.assertEqual(case_summary["params"]["input_tokens"], 64)
        self.assertEqual(case_summary["checks"], {"passed": 2, "total": 2})
        stats = case_summary["stats"]
        self.assertEqual(stats["prefill_tok_s"]["median"], 640.0)
        self.assertEqual(stats["decode_tok_s"]["median"], 16.0)
        self.assertEqual(stats["decode_step_tok_s"]["median"], 8.0)
        self.assertEqual(stats["draft_accept_rate"]["median"], 0.5)
        self.assertEqual(stats["mean_accept_len"]["median"], 2.0)
        self.assertEqual(stats["prefill_tok_s"]["n"], 2)
        self.assertIn("ttft_s", stats)
        self.assertIn("e2e_tok_s", stats)
        self.assertEqual([r["name"] for r in rows], ["small-r0", "small-r1"])
        for row in rows:
            self.assertEqual(row["kind"], "request")
            self.assertEqual(row["suite"], "single")
            self.assertEqual(row["prompt_tokens_sent"], 64)
            self.assertEqual(row["prompt_n"], 64)
            self.assertEqual(row["cache_n"], 0)
            self.assertTrue(row["no_cache_verified"])
            self.assertEqual(row["predicted_n"], 8)
            self.assertEqual(row["prefill_ms"], 100)
            self.assertEqual(row["decode_ms"], 500)
            self.assertEqual(row["true_decode_steps"], 4)
            self.assertTrue(row["checks"]["exact_input_pass"])
            self.assertTrue(row["checks"]["output_length_pass"])
            self.assertTrue(row["checks"]["retrieval_pass"])
            self.assertTrue(row["checks"]["passed"])
            self.assertIsNone(row["error"])
            self.assertNotIn("text", row)
        posts = [r for r in state["requests"] if r["path"] == "/completion"]
        warmup_posts = [r for r in posts if r["body"].get("stream") is False]
        trial_posts = [r for r in posts if r["body"].get("stream") is True]
        self.assertEqual(len(warmup_posts), 1)
        self.assertEqual(len(trial_posts), 2)
        prompts_sent = []
        for req in trial_posts:
            body = req["body"]
            self.assertFalse(body["cache_prompt"])
            self.assertEqual(body["temperature"], 0.0)
            self.assertEqual(body["seed"], 42)
            self.assertTrue(body["ignore_eos"])
            self.assertEqual(body["n_predict"], 8)
            self.assertEqual(len(body["prompt"]), 64)
            self.assertTrue(all(1000 <= t < 140000 for t in body["prompt"]))
            prompts_sent.append(tuple(body["prompt"]))
        self.assertNotEqual(prompts_sent[0], prompts_sent[1])

    def test_avalon_failure_modes(self):
        cases = [{"name": "small", "tokens": 64, "repeats": 1}]
        scenarios = [
            ("missing_timings", {"mode": "missing_timings"}, "timings"),
            ("no_final", {"mode": "no_final"}, "stop=true"),
            ("error_event", {"mode": "error_event"}, "stream boom"),
            ("http_error", {"mode": "http_error"}, "HTTP 500"),
            ("non_sse", {"mode": "non_sse"}, "expected SSE stream"),
            ("cache_hit", {"cache_n": 5}, "exact_input_pass"),
            ("short_output", {"output_override": 4}, "output_length_pass"),
        ]
        for label, overrides, expected in scenarios:
            with self.subTest(label=label):
                state = make_single_state()
                state["avalon"].update(overrides)
                with SingleFakeServerContext(state) as srv:
                    cfg = self.config_for("engine-llamaccp-avalon", srv.base_url, cases, npredict=8)
                    summary, rows, _ = self.run_and_validate(cfg, "engine-llamaccp-avalon", tag=label)
                self.assertFalse(summary["checks"]["passed"])
                self.assertEqual(summary["checks"]["failed"], ["small/r0"])
                self.assertEqual(summary["cases"][0]["checks"], {"passed": 0, "total": 1})
                self.assertEqual(summary["cases"][0]["stats"], {})
                self.assertFalse(rows[0]["checks"]["passed"])
                self.assertIn(expected, rows[0]["error"])
                if label in ("http_error", "non_sse"):
                    self.assertNotIn("SECRET-BODY-TEXT", rows[0]["error"])
                    self.assertNotIn("boom", rows[0]["error"])
                if label == "cache_hit":
                    self.assertFalse(rows[0]["no_cache_verified"])
                    self.assertEqual(rows[0]["cache_n"], 5)
                    self.assertTrue(rows[0]["checks"]["retrieval_pass"])
                if label == "short_output":
                    self.assertEqual(rows[0]["predicted_n"], 4)
                    self.assertTrue(rows[0]["checks"]["exact_input_pass"])
                    self.assertFalse(rows[0]["checks"]["output_length_pass"])


class SingleVllmTests(SingleTestBase):
    def test_vllm_streaming_single_passes_with_metrics_delta_and_polling(self):
        state = make_single_state()
        state["vllm"]["metrics_delay_s"] = 0.15
        cases = [{"name": "small", "tokens": 128, "repeats": 2}]
        with SingleFakeServerContext(state) as srv:
            cfg = self.config_for("engine-vllm-rocm", srv.base_url, cases, npredict=8)
            summary, rows, _ = self.run_and_validate(cfg, "engine-vllm-rocm")
        self.assertTrue(summary["checks"]["passed"], summary["checks"]["failed"])
        self.assertEqual(summary["protocol"]["prompt_mode"], "token_ids")
        self.assertEqual(summary["protocol"]["no_cache"]["method"],
                         "cache_salt+random_token_ids")
        self.assertTrue(summary["protocol"]["no_cache"]["verified"])
        engine_meta = summary["run"]["engine"]
        self.assertEqual(engine_meta["max_context"], 307200)
        self.assertEqual(engine_meta["quant"], "AWQ-W4A16")
        self.assertEqual(engine_meta["kv_dtype"], "bf16")
        self.assertEqual(engine_meta["speculative"], "mtp-2")
        self.assertEqual(engine_meta["profile"], "bf16-300k-mtp2")
        runtime = engine_meta["runtime"]
        self.assertEqual(runtime["engine_version"], "0.35.0+rocm101")
        self.assertTrue(runtime["spec_decode"]["available"])
        self.assertEqual(runtime["spec_decode"]["source"], "metrics")
        self.assertIsNone(runtime["spec_decode"]["reason"])
        self.assertEqual(runtime["spec_decode"]["metrics"], {
            "drafts": "vllm:spec_decode_num_drafts_total",
            "draft_tokens": "vllm:spec_decode_num_draft_tokens_total",
            "accepted": "vllm:spec_decode_num_accepted_tokens_total",
            "accepted_per_pos": None,
        })
        metric_source = summary["protocol"]["metric_source"]
        self.assertEqual(metric_source["prefill_tok_s"], "metrics")
        self.assertEqual(metric_source["decode_tok_s"], "metrics")
        self.assertEqual(metric_source["decode_step_tok_s"], "derived")
        self.assertEqual(metric_source["e2e_tok_s"], "client")
        self.assertEqual(metric_source["draft_accept_rate"], "metrics")
        stats = summary["cases"][0]["stats"]
        self.assertEqual(stats["prefill_tok_s"]["median"], 512.0)   # 128 / 0.25s
        self.assertEqual(stats["decode_tok_s"]["median"], 16.0)     # 8 / 0.5s
        self.assertEqual(stats["decode_step_tok_s"]["median"], 10.0)  # (8-3)/0.5s
        self.assertEqual(stats["draft_accept_rate"]["median"], 0.375)  # 3 / 8
        self.assertEqual(stats["mean_accept_len"]["median"], 1.75)   # 1 + 3/4
        self.assertIn("ttft_s", stats)
        for row in rows:
            self.assertEqual(row["prompt_n"], 128)
            self.assertEqual(row["predicted_n"], 8)
            self.assertEqual(row["cache_n"], 0)
            self.assertTrue(row["no_cache_verified"])
            self.assertEqual(row["prefill_ms"], 250)
            self.assertEqual(row["decode_ms"], 500)
            self.assertEqual(row["draft_n"], 8)
            self.assertEqual(row["draft_n_accepted"], 3)
            self.assertEqual(row["true_decode_steps"], 5)
            self.assertTrue(row["checks"]["passed"])
            # client wall excludes metrics polling: 0.15s polling must not leak into stats
            self.assertLess(row["client_wall_s"], 0.15)
        posts = [r for r in state["requests"]
                 if r["method"] == "POST" and r["path"] == "/v1/completions"]
        warmups = [r for r in posts if r["body"].get("stream") is not True]
        trials = [r for r in posts if r["body"].get("stream") is True]
        self.assertEqual(len(warmups), 1)
        self.assertEqual(len(trials), 2)
        salts = []
        for req in trials:
            body = req["body"]
            self.assertEqual(len(body["prompt"]), 128)
            self.assertEqual(body["max_tokens"], 8)
            self.assertEqual(body["temperature"], 0)
            self.assertEqual(body["seed"], 42)
            self.assertTrue(body["ignore_eos"])
            self.assertEqual(body["stream_options"], {"include_usage": True})
            self.assertRegex(body["cache_salt"], r"^[0-9a-f]{32}$")
            salts.append(body["cache_salt"])
        self.assertNotEqual(salts[0], salts[1])
        self.assertEqual(len(set(tuple(r["body"]["prompt"]) for r in trials)), 2)

    def test_vllm_contamination_and_failures(self):
        cases = [{"name": "small", "tokens": 128, "repeats": 1}]
        scenarios = [
            ("contamination", {"contamination": True}, "contaminated"),
            ("no_usage", {"mode": "no_usage"}, "usage"),
            ("no_terminate", {"mode": "no_terminate"}, "finish_reason"),
            ("http_error", {"mode": "http_error"}, "HTTP 500"),
            ("non_sse", {"mode": "non_sse"}, "expected SSE stream"),
            ("cached_tokens", {"cached_tokens": 5}, "exact_input_pass"),
            ("kv_mismatch", {"kv_mismatch": True}, "exact_input_pass"),
            ("short_output", {"completion_override": 4}, "output_length_pass"),
            ("invariant_mismatch", {"draft_steps": 20}, "spec_decode invariant mismatch"),
        ]
        for label, overrides, expected in scenarios:
            with self.subTest(label=label):
                state = make_single_state()
                state["vllm"].update(overrides)
                with SingleFakeServerContext(state) as srv:
                    cfg = self.config_for("engine-vllm-rocm", srv.base_url, cases, npredict=8)
                    summary, rows, _ = self.run_and_validate(cfg, "engine-vllm-rocm", tag=label)
                self.assertFalse(summary["checks"]["passed"])
                self.assertEqual(summary["checks"]["failed"], ["small/r0"])
                self.assertFalse(rows[0]["checks"]["passed"])
                self.assertTrue(rows[0]["error"])
                self.assertIn(expected, rows[0]["error"])
                if label in ("http_error", "non_sse"):
                    self.assertNotIn("SECRET-BODY-TEXT", rows[0]["error"])
                    self.assertNotIn("boom", rows[0]["error"])
                if label == "cached_tokens":
                    self.assertEqual(rows[0]["cache_n"], 5)
                    self.assertFalse(rows[0]["no_cache_verified"])
                if label == "kv_mismatch":
                    # cached_tokens=0 but prefill_kv_computed != prompt_tokens
                    self.assertFalse(rows[0]["no_cache_verified"])
                if label == "short_output":
                    self.assertEqual(rows[0]["predicted_n"], 4)
                    self.assertTrue(rows[0]["checks"]["exact_input_pass"])

    def test_vllm_metrics_http_error_does_not_leak_body(self):
        state = make_single_state()
        state["metrics_fail"] = True
        cases = [{"name": "small", "tokens": 128, "repeats": 1}]
        with SingleFakeServerContext(state) as srv:
            cfg = self.config_for("engine-vllm-rocm", srv.base_url, cases,
                                  npredict=8, warmup=False)
            summary, rows, _ = self.run_and_validate(cfg, "engine-vllm-rocm")
        self.assertFalse(summary["checks"]["passed"])
        self.assertIn("GET /metrics HTTP 500", rows[0]["error"])
        self.assertNotIn("SECRET-BODY-TEXT", rows[0]["error"])

    def test_vllm_check_metrics_uses_configured_metrics_path(self):
        state = make_single_state()
        state["allow_custom_metrics"] = True
        cases = [{"name": "small", "tokens": 128, "repeats": 1}]
        with SingleFakeServerContext(state) as srv:
            cfg = self.config_for("engine-vllm-rocm", srv.base_url, cases, npredict=8)
            cfg["endpoint"]["metrics_path"] = "/custom-metrics"
            client = HttpClient(cfg["endpoint"]["base_url"], api_key="test-key")
            adapter = create_adapter(cfg, client, key_error=None)
            outcome = adapter.run_check("metrics")
        self.assertTrue(outcome.passed, outcome.error)
        self.assertIn("/custom-metrics",
                      [r["path"] for r in state["requests"] if r["method"] == "GET"])

    def test_vllm_no_cache_verified_by_kv_when_details_missing(self):
        state = make_single_state()
        state["vllm"]["include_cached_details"] = False
        cases = [{"name": "small", "tokens": 128, "repeats": 1}]
        with SingleFakeServerContext(state) as srv:
            cfg = self.config_for("engine-vllm-rocm", srv.base_url, cases, npredict=8)
            summary, rows, _ = self.run_and_validate(cfg, "engine-vllm-rocm")
        self.assertTrue(summary["checks"]["passed"], summary["checks"]["failed"])
        row = rows[0]
        self.assertTrue(row["no_cache_verified"])
        self.assertEqual(row["cache_n"], 0)
        self.assertEqual(row["draft_accept_rate"], 0.375)
        self.assertTrue(row["checks"]["exact_input_pass"])

    def test_vllm_without_spec_metrics_omits_draft_fields(self):
        state = make_single_state()
        state["vllm"]["spec"] = False
        cases = [{"name": "small", "tokens": 128, "repeats": 1}]
        with SingleFakeServerContext(state) as srv:
            cfg = self.config_for("engine-vllm-rocm", srv.base_url, cases, npredict=8)
            summary, rows, _ = self.run_and_validate(cfg, "engine-vllm-rocm")
        self.assertTrue(summary["checks"]["passed"], summary["checks"]["failed"])
        row = rows[0]
        self.assertIsNone(row["draft_n"])
        self.assertIsNone(row["draft_n_accepted"])
        self.assertIsNone(row["draft_accept_rate"])
        self.assertIsNone(row["mean_accept_len"])
        self.assertIsNone(row["decode_step_tok_s"])
        stats = summary["cases"][0]["stats"]
        self.assertNotIn("draft_accept_rate", stats)
        self.assertNotIn("mean_accept_len", stats)
        self.assertIn("decode_tok_s", stats)
        runtime = summary["run"]["engine"]["runtime"]["spec_decode"]
        self.assertFalse(runtime["available"])
        self.assertIn("missing spec_decode counters", runtime["reason"])
        self.assertEqual(runtime["metrics"]["accepted_per_pos"], None)


class SingleStrataTests(SingleTestBase):
    def test_strata_exact_text_codes_streaming_passes(self):
        state = make_single_state()
        cases = [{"name": "small", "tokens": 768, "repeats": 2}]
        with fake_strata_encoder(), SingleFakeServerContext(state) as srv:
            cfg = self.config_for("engine-strata-rdna3", srv.base_url, cases, npredict=8)
            summary, rows, _ = self.run_and_validate(cfg, "engine-strata-rdna3")
        self.assertTrue(summary["checks"]["passed"], summary["checks"]["failed"])
        self.assertEqual(summary["protocol"]["prompt_mode"], "text_exact")
        self.assertEqual(summary["protocol"]["no_cache"]["method"],
                         "cache_prompt_false+server_cache_on+cache_buster_head")
        self.assertTrue(summary["protocol"]["no_cache"]["verified"])
        engine_meta = summary["run"]["engine"]
        self.assertEqual(engine_meta["profile"], "dflash2")
        self.assertEqual(engine_meta["speculative"], "dflash2")
        self.assertEqual(engine_meta["max_context"], 135168)
        self.assertEqual(engine_meta["quant"], "UD-Q4_K_M")
        self.assertEqual(engine_meta["kv_dtype"], "int8")
        stats = summary["cases"][0]["stats"]
        self.assertEqual(stats["prefill_tok_s"]["median"], 6400.0)   # 768 / 0.12s
        self.assertEqual(stats["decode_tok_s"]["median"], 13.33)     # 8 / 0.6s
        self.assertEqual(stats["draft_accept_rate"]["median"], 0.5)  # 6 / 12
        self.assertEqual(stats["decode_step_tok_s"]["median"], 3.33)  # (8-6)/0.6s
        self.assertEqual(stats["mean_accept_len"]["median"], 4.0)    # 8 / 2
        for row in rows:
            self.assertEqual(row["prompt_tokens_sent"], 768)
            self.assertEqual(row["prompt_n"], 768)
            self.assertEqual(row["cache_n"], 0)
            self.assertTrue(row["no_cache_verified"])
            self.assertEqual(row["predicted_n"], 8)
            self.assertEqual(row["prefill_ms"], 120)
            self.assertEqual(row["decode_ms"], 600)
            self.assertEqual(row["draft_n"], 12)
            self.assertEqual(row["draft_n_accepted"], 6)
            self.assertEqual(row["true_decode_steps"], 2)
            self.assertTrue(row["checks"]["retrieval_pass"])
            self.assertTrue(row["checks"]["passed"])
        posts = [r for r in state["requests"]
                 if r["method"] == "POST" and r["path"] == "/v1/chat/completions"]
        warmups = [r for r in posts if r["body"]["messages"][0]["content"] == WARMUP_TEXT]
        trials = [r for r in posts if r["body"]["messages"][0]["content"] != WARMUP_TEXT]
        self.assertEqual(len(warmups), 1)
        self.assertEqual(len(trials), 2)
        texts = []
        for req in trials:
            body = req["body"]
            text = body["messages"][0]["content"]
            self.assertEqual(len(text), 768)
            for code in prompts.CODES:
                self.assertIn(code, text)
            self.assertFalse(body["cache_prompt"])
            self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
            self.assertTrue(body["stream"])
            self.assertEqual(body["stream_options"], {"include_usage": True})
            self.assertEqual(body["max_tokens"], 8)
            self.assertEqual(body["temperature"], 0)
            self.assertEqual(body["seed"], 42)
            texts.append(text)
        self.assertNotEqual(texts[0], texts[1])

    def test_strata_retrieval_none_builds_plain_text(self):
        state = make_single_state()
        cases = [{"name": "small", "tokens": 768, "repeats": 1}]
        with fake_strata_encoder(), SingleFakeServerContext(state) as srv:
            cfg = self.config_for("engine-strata-rdna3", srv.base_url, cases,
                                  npredict=8, retrieval="none")
            summary, rows, _ = self.run_and_validate(cfg, "engine-strata-rdna3")
        self.assertTrue(summary["checks"]["passed"], summary["checks"]["failed"])
        self.assertTrue(rows[0]["checks"]["retrieval_pass"])
        trials = [r for r in state["requests"]
                  if r["method"] == "POST" and r["path"] == "/v1/chat/completions"
                  and r["body"]["messages"][0]["content"] != WARMUP_TEXT]
        text = trials[0]["body"]["messages"][0]["content"]
        self.assertEqual(len(text), 768)
        for code in prompts.CODES:
            self.assertNotIn(code, text)

    def test_strata_failure_modes_and_nospec(self):
        cases = [{"name": "small", "tokens": 768, "repeats": 1}]
        scenarios = [
            ("cache_hit", {"cache_n": 64}, "exact_input_pass"),
            ("missing_codes", {"mode": "missing_codes"}, "retrieval_pass"),
            ("missing_timings", {"mode": "missing_timings"}, "timings"),
            ("no_terminate", {"mode": "no_terminate"}, "finish_reason"),
            ("http_error", {"mode": "http_error"}, "HTTP 500"),
            ("non_sse", {"mode": "non_sse"}, "expected SSE stream"),
            ("short_output", {"output_override": 4}, "output_length_pass"),
            ("prompt_mismatch", {"prompt_override": 400}, "exact_input_pass"),
        ]
        for label, overrides, expected in scenarios:
            with self.subTest(label=label):
                state = make_single_state()
                state["strata"].update(overrides)
                with fake_strata_encoder(), SingleFakeServerContext(state) as srv:
                    cfg = self.config_for("engine-strata-rdna3", srv.base_url, cases, npredict=8)
                    summary, rows, _ = self.run_and_validate(cfg, "engine-strata-rdna3", tag=label)
                self.assertFalse(summary["checks"]["passed"])
                self.assertEqual(summary["checks"]["failed"], ["small/r0"])
                self.assertFalse(rows[0]["checks"]["passed"])
                self.assertIn(expected, rows[0]["error"])
                if label == "missing_codes":
                    self.assertTrue(rows[0]["checks"]["exact_input_pass"])
                    self.assertTrue(rows[0]["checks"]["output_length_pass"])
                    self.assertFalse(rows[0]["checks"]["retrieval_pass"])
                    self.assertIn("ALPHA-7391", rows[0]["error"])
                if label in ("http_error", "non_sse"):
                    self.assertNotIn("SECRET-BODY-TEXT", rows[0]["error"])
                    self.assertNotIn("boom", rows[0]["error"])
                if label == "cache_hit":
                    self.assertFalse(rows[0]["no_cache_verified"])
                    self.assertEqual(rows[0]["cache_n"], 64)
                    self.assertFalse(summary["protocol"]["no_cache"]["verified"])
                if label == "prompt_mismatch":
                    # SPEC §5.4: Strata no-cache proof also requires prompt_n == target
                    self.assertEqual(rows[0]["prompt_n"], 400)
                    self.assertFalse(rows[0]["no_cache_verified"])
                    self.assertFalse(summary["protocol"]["no_cache"]["verified"])

        # nospec profile: no draft fields, still passes and omits draft metrics
        state = make_single_state()
        state["strata"]["draft"] = False
        with fake_strata_encoder(), SingleFakeServerContext(state) as srv:
            cfg = self.config_for("engine-strata-rdna3", srv.base_url, cases, npredict=8)
            summary, rows, _ = self.run_and_validate(cfg, "engine-strata-rdna3")
        self.assertTrue(summary["checks"]["passed"], summary["checks"]["failed"])
        row = rows[0]
        self.assertIsNone(row["draft_n"])
        self.assertIsNone(row["draft_n_accepted"])
        self.assertIsNone(row["draft_accept_rate"])
        self.assertIsNone(row["decode_step_tok_s"])
        self.assertIsNone(row["mean_accept_len"])
        self.assertNotIn("draft_accept_rate", summary["cases"][0]["stats"])


class SinglePreflightTests(SingleTestBase):
    def test_config_validation_errors_before_requests(self):
        state = make_single_state()
        cases = [{"name": "small", "tokens": 64, "repeats": 1}]
        with SingleFakeServerContext(state) as srv:
            # token_ids + retrieval=codes rejected
            cfg = self.config_for("engine-llamaccp-avalon", srv.base_url, cases,
                                  retrieval="codes")
            with self.assertRaises(ValueError):
                single.run_single(cfg, "engine-llamaccp-avalon/20261224-0000-single", "single")
            # max(tokens)+npredict > max_context rejected
            cfg = self.config_for("engine-llamaccp-avalon", srv.base_url, cases, npredict=8)
            cfg["limits"]["max_context"] = 70
            with self.assertRaises(ValueError) as ctx:
                single.run_single(cfg, "engine-llamaccp-avalon/20261224-0001-single", "single")
            self.assertIn("max_context", str(ctx.exception))
            # duplicate case names rejected
            cfg = self.config_for("engine-llamaccp-avalon", srv.base_url,
                                  [{"name": "dup", "tokens": 64}, {"name": "dup", "tokens": 32}],
                                  npredict=8)
            with self.assertRaises(ValueError):
                single.run_single(cfg, "engine-llamaccp-avalon/20261224-0002-single", "single")
            # adapter capability mismatch: Strata does not support token_ids
            cfg = self.config_for("engine-strata-rdna3", srv.base_url, cases,
                                  npredict=8, prompt_mode="token_ids", retrieval="none")
            with self.assertRaises(ValueError) as ctx:
                single.run_single(cfg, "engine-strata-rdna3/20261224-0003-single", "single")
            self.assertIn("prompt_mode", str(ctx.exception))
            # missing key rejected before requests
            cfg = self.config_for("engine-llamaccp-avalon", srv.base_url, cases, npredict=8,
                                  key_file_path=str(self.tmpdir / "missing-key"))
            with self.assertRaises(RuntimeError) as ctx:
                single.run_single(cfg, "engine-llamaccp-avalon/20261224-0004-single", "single")
            self.assertIn("api key unavailable", str(ctx.exception))
            # Strata preflight builds the exact encoder from the local mirror before any request
            cfg = self.config_for("engine-strata-rdna3", srv.base_url, cases, npredict=8)
            cfg["remote"]["local_encoder_dir"] = "engine-strata-rdna3/data/missing-mirror"
            with self.assertRaises(RuntimeError) as ctx:
                single.run_single(cfg, "engine-strata-rdna3/20261224-0005-single", "single")
            self.assertIn("sync-encoder", str(ctx.exception))
            self.assertEqual(state["requests"], [])

    def test_warmup_failure_aborts(self):
        state = make_single_state()
        state["warmup_fail"] = True
        cases = [{"name": "small", "tokens": 64, "repeats": 1}]
        with SingleFakeServerContext(state) as srv:
            cfg = self.config_for("engine-llamaccp-avalon", srv.base_url, cases, npredict=8)
            with self.assertRaises(RuntimeError) as ctx:
                single.run_single(cfg, "engine-llamaccp-avalon/20261224-0000-single", "single")
            self.assertIn("warmup", str(ctx.exception))
            # only the warmup request was sent
            posts = [r for r in state["requests"] if r["method"] == "POST"]
            self.assertEqual(len(posts), 1)

    def test_vllm_missing_metrics_fails_at_warmup(self):
        state = make_single_state()
        state["metrics_omit_vllm"] = True
        cases = [{"name": "small", "tokens": 128, "repeats": 1}]
        with SingleFakeServerContext(state) as srv:
            cfg = self.config_for("engine-vllm-rocm", srv.base_url, cases, npredict=8)
            with self.assertRaises(RuntimeError) as ctx:
                single.run_single(cfg, "engine-vllm-rocm/20261224-0000-single", "single")
            self.assertIn("missing required metrics", str(ctx.exception))
            self.assertEqual([r for r in state["requests"] if r["method"] == "POST"], [])

    def test_warmup_disabled_skips_warmup_request(self):
        state = make_single_state()
        cases = [{"name": "small", "tokens": 64, "repeats": 1}]
        with SingleFakeServerContext(state) as srv:
            cfg = self.config_for("engine-llamaccp-avalon", srv.base_url, cases,
                                  npredict=8, warmup=False)
            summary, rows, _ = self.run_and_validate(cfg, "engine-llamaccp-avalon")
        self.assertTrue(summary["checks"]["passed"])
        self.assertFalse(summary["protocol"]["warmup"])
        posts = [r for r in state["requests"]
                 if r["method"] == "POST" and r["path"] == "/completion"]
        self.assertEqual(len(posts), 1)
        self.assertTrue(posts[0]["body"]["stream"])


class ResourceSamplerIntegrationTests(SingleTestBase):
    def test_vram_and_memory_fields_feed_stats(self):
        card_dir = self.tmpdir / "card0" / "device"
        card_dir.mkdir(parents=True)
        (card_dir / "mem_info_vram_used").write_text(str(2 * 2 ** 30), encoding="ascii")
        (card_dir / "mem_info_vram_total").write_text(str(8 * 2 ** 30), encoding="ascii")
        meminfo = self.tmpdir / "meminfo"
        meminfo.write_text("MemTotal: 100 kB\nMemAvailable: 1048576 kB\n", encoding="ascii")
        state = make_single_state()
        cases = [{"name": "small", "tokens": 64, "repeats": 1}]
        with mock.patch.object(sampler_module, "VRAM_GLOB",
                               str(card_dir / "mem_info_vram_used")), \
                mock.patch.object(sampler_module, "MEMINFO_PATH", str(meminfo)), \
                SingleFakeServerContext(state) as srv:
            cfg = self.config_for("engine-llamaccp-avalon", srv.base_url, cases, npredict=8)
            summary, rows, _ = self.run_and_validate(cfg, "engine-llamaccp-avalon")
        self.assertTrue(summary["checks"]["passed"], summary["checks"]["failed"])
        row = rows[0]
        self.assertEqual(row["vram_before_bytes"], 2 * 2 ** 30)
        self.assertEqual(row["vram_peak_bytes"], 2 * 2 ** 30)
        self.assertEqual(row["vram_total_bytes"], 8 * 2 ** 30)
        self.assertEqual(row["vram_cards"], {
            "card0": {
                "before_bytes": 2 * 2 ** 30,
                "peak_bytes": 2 * 2 ** 30,
                "total_bytes": 8 * 2 ** 30,
            }
        })
        self.assertEqual(row["mem_available_before_bytes"], 2 ** 30)
        self.assertEqual(row["mem_available_min_bytes"], 2 ** 30)
        stats = summary["cases"][0]["stats"]
        self.assertEqual(stats["vram_peak_gib"]["median"], 2.0)
        self.assertEqual(stats["vram_total_gib"]["median"], 8.0)
        self.assertEqual(stats["mem_avail_min_gib"]["median"], 1.0)
        self.assertEqual(stats["vram_before_gib"]["median"], 2.0)
        self.assertEqual(stats["vram_peak_delta_gib"]["median"], 0.0)
        self.assertEqual(stats["mem_avail_before_gib"]["median"], 1.0)
        self.assertEqual(stats["mem_avail_drop_gib"]["median"], 0.0)

    def test_sampler_per_card_peaks_baseline_and_deltas(self):
        cards = {}
        for name, used_gib, total_gib in (("card0", 2, 8), ("card1", 1, 16)):
            device_dir = self.tmpdir / name / "device"
            device_dir.mkdir(parents=True)
            (device_dir / "mem_info_vram_used").write_text(str(used_gib * 2 ** 30),
                                                           encoding="ascii")
            (device_dir / "mem_info_vram_total").write_text(str(total_gib * 2 ** 30),
                                                            encoding="ascii")
            cards[name] = device_dir
        meminfo = self.tmpdir / "meminfo"
        meminfo.write_text("MemTotal: 100 kB\nMemAvailable: 4194304 kB\n", encoding="ascii")
        glob_path = str(self.tmpdir / "card*" / "device" / "mem_info_vram_used")
        with mock.patch.object(sampler_module, "VRAM_GLOB", glob_path), \
                mock.patch.object(sampler_module, "MEMINFO_PATH", str(meminfo)):
            s = sampler_module.ResourceSampler()
            s.sample_once()  # baseline: card0 2 GiB, card1 1 GiB, MemAvailable 4 GiB
            (cards["card0"] / "mem_info_vram_used").write_text(str(3 * 2 ** 30),
                                                               encoding="ascii")
            (cards["card1"] / "mem_info_vram_used").write_text(str(5 * 2 ** 30),
                                                               encoding="ascii")
            meminfo.write_text("MemTotal: 100 kB\nMemAvailable: 1048576 kB\n", encoding="ascii")
            s.sample_once()  # peak: card0 3 GiB, card1 5 GiB, MemAvailable 1 GiB

        self.assertEqual(s.vram_before_bytes(), 2 * 2 ** 30)
        self.assertEqual(s.mem_available_before_bytes(), 4 * 2 ** 30)
        self.assertEqual(s.vram_peak_bytes(), 5 * 2 ** 30)
        self.assertEqual(s.vram_total_bytes(), 16 * 2 ** 30)
        self.assertEqual(s.mem_available_min_bytes(), 2 ** 30)
        self.assertEqual(s.vram_cards_summary(), {
            "card0": {"before_bytes": 2 * 2 ** 30, "peak_bytes": 3 * 2 ** 30,
                      "total_bytes": 8 * 2 ** 30},
            "card1": {"before_bytes": 1 * 2 ** 30, "peak_bytes": 5 * 2 ** 30,
                      "total_bytes": 16 * 2 ** 30},
        })
        row = {
            "vram_before_bytes": s.vram_before_bytes(),
            "vram_peak_bytes": s.vram_peak_bytes(),
            "vram_total_bytes": s.vram_total_bytes(),
            "mem_available_before_bytes": s.mem_available_before_bytes(),
            "mem_available_min_bytes": s.mem_available_min_bytes(),
        }
        self.assertEqual(metrics.resource_stat_value(row, "vram_before_gib"), 2.0)
        self.assertEqual(metrics.resource_stat_value(row, "vram_peak_gib"), 5.0)
        self.assertEqual(metrics.resource_stat_value(row, "vram_peak_delta_gib"), 3.0)
        self.assertEqual(metrics.resource_stat_value(row, "mem_avail_before_gib"), 4.0)
        self.assertEqual(metrics.resource_stat_value(row, "mem_avail_min_gib"), 1.0)
        self.assertEqual(metrics.resource_stat_value(row, "mem_avail_drop_gib"), 3.0)
        self.assertEqual(
            metrics.collect_stat_values([row, {}], "vram_peak_delta_gib"), [3.0]
        )
        self.assertIsNone(metrics.resource_stat_value({}, "vram_peak_gib"))
        self.assertIsNone(metrics.resource_stat_value(
            {"vram_peak_bytes": 1}, "vram_peak_delta_gib"
        ))


class SingleCliTests(SingleTestBase):
    def test_run_local_exit_codes_and_results(self):
        state = make_single_state()
        cases = [{"name": "small", "tokens": 64, "repeats": 1}]
        with SingleFakeServerContext(state) as srv:
            cfg = self.config_for("engine-llamaccp-avalon", srv.base_url, cases, npredict=8)
            cfg_path = self.tmpdir / "eval.json"
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            out_ok = self.tmpdir / "ok"
            code = cli_main([
                "run-local", "--config", str(cfg_path), "--suite", "single",
                "--run-id", "engine-llamaccp-avalon/20261224-0000-single", "--tag", "single",
                "--out-dir", str(out_ok),
            ])
            self.assertEqual(code, 0)
            self.assertTrue((out_ok / "summary.json").is_file())
            self.assertTrue((out_ok / "requests.jsonl").is_file())
            ok_summary = json.loads((out_ok / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(ok_summary["checks"]["passed"])
            ok_summary_bytes = (out_ok / "summary.json").read_bytes()

            # existing non-empty out-dir -> refused, previous results untouched
            code = cli_main([
                "run-local", "--config", str(cfg_path), "--suite", "single",
                "--run-id", "engine-llamaccp-avalon/20261224-0000-single", "--tag", "single",
                "--out-dir", str(out_ok),
            ])
            self.assertEqual(code, 1)
            self.assertEqual((out_ok / "summary.json").read_bytes(), ok_summary_bytes)

            # assertion failure -> exit code 2 with results written
            state["avalon"]["output_override"] = 4
            out_bad = self.tmpdir / "bad"
            code = cli_main([
                "run-local", "--config", str(cfg_path), "--suite", "single",
                "--run-id", "engine-llamaccp-avalon/20261224-0001-single", "--tag", "single",
                "--out-dir", str(out_bad),
            ])
            self.assertEqual(code, 2)
            bad_summary = json.loads((out_bad / "summary.json").read_text(encoding="utf-8"))
            self.assertFalse(bad_summary["checks"]["passed"])
            self.assertEqual(bad_summary["checks"]["failed"], ["small/r0"])

            # warmup failure -> exit code 1, no results written
            state["avalon"]["output_override"] = None
            state["warmup_fail"] = True
            out_abort = self.tmpdir / "abort"
            code = cli_main([
                "run-local", "--config", str(cfg_path), "--suite", "single",
                "--run-id", "engine-llamaccp-avalon/20261224-0002-single", "--tag", "single",
                "--out-dir", str(out_abort),
            ])
            self.assertEqual(code, 1)
            self.assertFalse((out_abort / "summary.json").is_file())


class MetricsAndPromptsUnitTests(unittest.TestCase):
    def test_metric_formulas_and_rounding(self):
        self.assertAlmostEqual(metrics.prefill_tok_s(100, 250), 400.0)
        self.assertIsNone(metrics.prefill_tok_s(100, 0))
        self.assertAlmostEqual(metrics.decode_tok_s(50, 2000), 25.0)
        self.assertIsNone(metrics.decode_tok_s(50, None))
        self.assertEqual(metrics.true_decode_steps(8, 3), 5)
        self.assertEqual(metrics.true_decode_steps(3, 8), 0)
        self.assertAlmostEqual(metrics.decode_step_tok_s(8, 3, 500), 10.0)
        self.assertIsNone(metrics.decode_step_tok_s(8, None, 500))
        self.assertAlmostEqual(metrics.e2e_tok_s(8, 2.0), 4.0)
        self.assertAlmostEqual(metrics.draft_accept_rate(3, 8), 0.375)
        self.assertIsNone(metrics.draft_accept_rate(0, 0))
        self.assertAlmostEqual(metrics.mean_accept_len(8, 3), 8 / 5)
        self.assertAlmostEqual(metrics.mean_accept_len(8, 3, draft_steps=4), 1.75)
        self.assertIsNone(metrics.mean_accept_len(8, 8))
        self.assertEqual(metrics.round_metric("prefill_tok_s", 4266.666), 4266.7)
        self.assertEqual(metrics.round_metric("decode_tok_s", 13.3333), 13.33)
        self.assertEqual(metrics.round_metric("draft_accept_rate", 0.12345), 0.1235)
        self.assertEqual(metrics.round_ms(99.6), 100)
        self.assertIsNone(metrics.round_ms(None))

    def test_aggregate_stat_block(self):
        block = metrics.aggregate([1.0, 2.0, 3.0], 1)
        self.assertEqual(block, {"median": 2.0, "min": 1.0, "max": 3.0, "mean": 2.0, "n": 3})
        block_even = metrics.aggregate([10.0, 20.0], 1)
        self.assertEqual(block_even["median"], 15.0)
        self.assertEqual(block_even["n"], 2)
        empty = metrics.aggregate([None], 1)
        self.assertEqual(empty, {"median": None, "min": None, "max": None, "mean": None, "n": 0})

    def test_parse_prometheus(self):
        text = "\n".join([
            "# HELP vllm:x help",
            "# TYPE vllm:x counter",
            'vllm:x_total{engine="0",position="0"} 10.0',
            'vllm:x_total{engine="0",position="1"} 5.0 1700000000000',
            'vllm:nan_metric NaN',
            'vllm:inf_metric +Inf',
            'vllm:simple 3',
            "",
        ])
        parsed = metrics.parse_prometheus(text)
        self.assertEqual(parsed["vllm:x_total"], 15.0)
        self.assertEqual(parsed["vllm:simple"], 3.0)
        self.assertNotIn("vllm:nan_metric", parsed)
        self.assertNotIn("vllm:inf_metric", parsed)

    def test_random_token_ids_and_trial_seed(self):
        a = prompts.random_token_ids(16, 2001)
        b = prompts.random_token_ids(16, 2001)
        c = prompts.random_token_ids(16, 2002)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertTrue(all(1000 <= t < 140000 for t in a))
        # smaller vocab clamps the upper bound
        small = prompts.random_token_ids(64, 7, vocab_size=5001)
        self.assertTrue(all(1000 <= t < 5000 for t in small))
        self.assertEqual(
            [prompts.trial_seed(0, i) for i in range(3)], [2001, 2002, 2003]
        )
        self.assertEqual(prompts.trial_seed(1, 0), 3001)

    def test_build_exact_text_chars(self):
        def char_count(text: str) -> int:
            return len(text)

        text = prompts.build_exact_text(char_count, 512, "tag-small-r0", "codes")
        self.assertEqual(len(text), 512)
        for code in prompts.CODES:
            self.assertIn(code, text)
        plain = prompts.build_exact_text(char_count, 512, "tag-small-r1", "none")
        self.assertEqual(len(plain), 512)
        for code in prompts.CODES:
            self.assertNotIn(code, plain)
        with self.assertRaises(RuntimeError):
            prompts.build_exact_text(char_count, 10, "tag", "none")


if __name__ == "__main__":
    unittest.main()
