"""Offline tests for the concurrency suite, adapter concurrency paths and eval-config sync.

Run from the repo root:
    python -m unittest discover -s eval/tests -t . -p "test_*.py" -v
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import subprocess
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
from eval.harness.cli import main as cli_main  # noqa: E402
from eval.harness.engine_config import (active_baseline_name, load_engine_config,  # noqa: E402
                                        public_config)
from eval.harness.http_client import HttpClient  # noqa: E402
from eval.harness.result import write_result  # noqa: E402
from eval.harness.suites import concurrency  # noqa: E402

SYNC_SCRIPT = REPO_ROOT / "engine-llamaccp-avalon" / "scripts" / "sync-eval-config.py"


def load_repo_config(engine: str) -> dict:
    return load_engine_config(REPO_ROOT / engine / "config" / "eval.json")


def make_conc_state() -> dict:
    return {
        "key": "test-key",
        "lock": threading.Lock(),
        "requests": [],
        "active": 0,
        "max_active": 0,
        "next_slot": 0,
        "stream_delay_s": 0.0,
        "fail_first_token": None,
        "warmup_fail": False,
        "props_status": 200,
        "props": {"n_ctx": 262144, "total_slots": 2, "n_vocab": 151936},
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
        },
        "vllm": {
            "mode": "ok",
            "cached_tokens": 0,
            "include_cached_details": True,
            "prompt_override": None,
            "completion_override": None,
        },
    }


def _record(state: dict, method: str, path: str, body=None) -> None:
    with state["lock"]:
        state["requests"].append({"method": method, "path": path, "body": body})


class ConcFakeHandler(BaseHTTPRequestHandler):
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

    def _enter_stream(self) -> int:
        st = self.state
        with st["lock"]:
            st["active"] += 1
            if st["active"] > st["max_active"]:
                st["max_active"] = st["active"]
            total_slots = st["props"].get("total_slots")
            slots = total_slots if isinstance(total_slots, int) and total_slots > 0 else 1
            slot = st["next_slot"] % slots
            st["next_slot"] += 1
        return slot

    def _leave_stream(self) -> None:
        with self.state["lock"]:
            self.state["active"] -= 1

    def do_GET(self):  # noqa: N802
        path = self.path.split("?", 1)[0]
        st = self.state
        _record(st, "GET", path)
        if path == "/props":
            if not self._authorized():
                self._send_json(401, {"error": "Unauthorized"})
                return
            if st.get("props_status", 200) != 200:
                body = b"SECRET-BODY-TEXT"
                self.send_response(st["props_status"])
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self._send_json(200, st["props"])
        elif path == "/metrics":
            self._send_json(200, {"ok": True})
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
        if path not in ("/completion", "/v1/completions"):
            self._send_json(404, {"error": {"message": "not found"}})
            return
        if not self._authorized():
            self._send_json(401, {"error": "Unauthorized"})
            return
        if path == "/completion":
            self._avalon(body)
        else:
            self._vllm(body)

    # ------------------------------------------------------------------ Avalon /completion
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
        slot = self._enter_stream()
        try:
            mode = cfg["mode"]
            prompt = body.get("prompt") if isinstance(body.get("prompt"), list) else []
            fail_token = st.get("fail_first_token")
            if mode == "http_error" or (
                fail_token is not None and prompt and prompt[0] == fail_token
            ):
                self._send_json(500, {"error": {"message": "avalon boom"}})
                return
            if mode == "non_sse":
                self._send_json(200, {"content": "SECRET-BODY-TEXT"})
                return
            self._start_sse()
            if mode == "error_event":
                self._sse({"error": {"message": "stream boom"}})
                return
            pn = cfg["prompt_override"] if cfg["prompt_override"] is not None else len(prompt)
            npredict = int(body.get("n_predict") or 0)
            pred = cfg["output_override"] if cfg["output_override"] is not None else npredict
            self.wfile.write(b":\n\n")
            self.wfile.flush()
            self._sse({"index": 0, "content": "tok", "tokens": [11], "stop": False,
                       "id_slot": slot, "tokens_predicted": 1, "tokens_evaluated": pn})
            if st.get("stream_delay_s"):
                time.sleep(st["stream_delay_s"])
            for step in range(2, 4):
                self._sse({"index": 0, "content": f"tok{step}", "tokens": [11 + step],
                           "stop": False, "id_slot": slot, "tokens_predicted": step,
                           "tokens_evaluated": pn})
            if mode == "no_final":
                return
            final = {"index": 0, "content": {}, "tokens": [], "stop": True, "id_slot": slot,
                     "tokens_predicted": pred, "tokens_evaluated": pn,
                     "tokens_cached": cfg["cache_n"]}
            if mode != "missing_timings":
                timings = {
                    "prompt_n": pn, "cache_n": cfg["cache_n"],
                    "prompt_ms": cfg["prompt_ms"], "predicted_n": pred,
                    "predicted_ms": cfg["predicted_ms"],
                }
                if cfg.get("include_draft", True):
                    timings["draft_n"] = cfg["draft_n"]
                    timings["draft_n_accepted"] = cfg["draft_n_accepted"]
                final["timings"] = timings
            self._sse(final)
        finally:
            self._leave_stream()

    # ------------------------------------------------------------------ vLLM /v1/completions
    def _vllm(self, body: dict) -> None:
        st = self.state
        cfg = st["vllm"]
        if body.get("stream") is not True:
            if st["warmup_fail"]:
                self._send_json(500, {"error": {"message": "warmup boom"}})
                return
            prompt = body.get("prompt") if isinstance(body.get("prompt"), list) else []
            self._send_json(200, {
                "choices": [{"text": "warm", "finish_reason": "length"}],
                "usage": {"prompt_tokens": len(prompt), "completion_tokens": 16},
            })
            return
        self._enter_stream()
        try:
            mode = cfg["mode"]
            prompt = body.get("prompt") if isinstance(body.get("prompt"), list) else []
            fail_token = st.get("fail_first_token")
            if mode == "http_error" or (
                fail_token is not None and prompt and prompt[0] == fail_token
            ):
                self._send_json(500, {"error": {"message": "vllm boom"}})
                return
            if mode == "non_sse":
                self._send_json(200, {"choices": [{"text": "SECRET-BODY-TEXT"}]})
                return
            pn = cfg["prompt_override"] if cfg["prompt_override"] is not None else len(prompt)
            npredict = int(body.get("max_tokens") or 0)
            comp = cfg["completion_override"] if cfg["completion_override"] is not None else npredict
            cached = cfg["cached_tokens"]
            self._start_sse()
            if mode == "error_event":
                self._sse({"error": {"message": "stream boom"}})
                return
            self._sse({"id": "cmpl-1", "object": "text_completion",
                       "choices": [{"index": 0, "text": "Hello", "finish_reason": None}]})
            if st.get("stream_delay_s"):
                time.sleep(st["stream_delay_s"])
            self._sse({"id": "cmpl-1", "object": "text_completion",
                       "choices": [{"index": 0, "text": " world", "finish_reason": None}]})
            if mode != "no_terminate":
                self._sse({"id": "cmpl-1", "object": "text_completion",
                           "choices": [{"index": 0, "text": "", "finish_reason": "length"}]})
                if mode != "no_usage":
                    usage = {"prompt_tokens": pn, "completion_tokens": comp,
                             "total_tokens": pn + comp}
                    if cfg.get("include_cached_details", True):
                        usage["prompt_tokens_details"] = {"cached_tokens": cached}
                    self._sse({"id": "cmpl-1", "object": "text_completion",
                               "choices": [], "usage": usage})
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
        finally:
            self._leave_stream()


class ConcFakeServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, state: dict):
        super().__init__(("127.0.0.1", 0), ConcFakeHandler)
        self.state = state


class ConcFakeServerContext:
    def __init__(self, state: dict):
        self.state = state
        self.server = ConcFakeServer(state)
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


class ConcurrencyTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tmpdir = Path(self.tmp.name)
        self.key_file = self.tmpdir / "api-key"
        self.key_file.write_text("test-key\n", encoding="utf-8")

    def config_for(self, engine: str, base_url: str, *, levels=None, prompt_tokens=None,
                   npredict: int = 8, repeats: int = 1, roles=None,
                   warmup: bool | None = None, max_streams: int | None = None,
                   key_file_path: str | None = None, **node_overrides) -> dict:
        cfg = copy.deepcopy(load_repo_config(engine))
        cfg["endpoint"]["base_url"] = base_url
        cfg["endpoint"]["api_key_file"] = str(
            key_file_path if key_file_path is not None else self.key_file
        )
        if warmup is not None:
            cfg["warmup"] = warmup
        if max_streams is not None:
            cfg["limits"]["max_streams"] = max_streams
        elif levels:
            # 用例只关心 levels；活动基线可能是单槽（B），把 max_streams 抬到 levels 的最大值，
            # 否则 _parse_suite_config 会按"levels 超过 max_streams"直接拒绝。
            cfg["limits"]["max_streams"] = max(max_streams or 0, max(levels))
        node = cfg["suites"]["concurrency"]
        if roles is not None:
            node.pop("levels", None)
            node.pop("prompt_tokens", None)
            node["roles"] = roles
        else:
            if levels is not None:
                node["levels"] = levels
            if prompt_tokens is not None:
                node["prompt_tokens"] = prompt_tokens
        node["npredict"] = npredict
        node["repeats"] = repeats
        node.update(node_overrides)
        return cfg

    def run_and_validate(self, cfg: dict, engine: str, tag: str = "concurrency"):
        run_id = f"{engine}/20261224-0000-{tag}"
        summary, rows = concurrency.run_concurrency(cfg, run_id, tag)
        out_dir = self.tmpdir / f"out-{time.monotonic_ns()}"
        write_result(out_dir, summary, rows)
        summary_text = (out_dir / "summary.json").read_text(encoding="utf-8")
        rows_text = (out_dir / "requests.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("test-key", summary_text)
        self.assertNotIn("test-key", rows_text)
        summary_schema = schema_check.load_schema("summary.schema.json")
        request_schema = schema_check.load_schema("request.schema.json")
        written = json.loads(summary_text)
        self.assertEqual(schema_check.validate(written, summary_schema), [])
        lines = [json.loads(line) for line in rows_text.splitlines()]
        self.assertEqual(len(lines), len(rows))
        for i, row in enumerate(lines):
            self.assertEqual(schema_check.validate(row, request_schema, path=f"$[{i}]"), [])
        return summary, rows, out_dir

    def stream_posts(self, state: dict, path: str) -> list[dict]:
        return [
            r for r in state["requests"]
            if r["method"] == "POST" and r["path"] == path
            and r["body"].get("stream") is True
        ]


class ConcurrencyConfigTests(unittest.TestCase):
    def test_repo_concurrency_configs(self):
        avalon_dir = REPO_ROOT / "engine-llamaccp-avalon" / "config" / "eval.json"
        avalon_h = load_engine_config(avalon_dir, "H")
        avalon_b = load_engine_config(avalon_dir, "B")
        avalon_i = load_engine_config(avalon_dir, "I")
        avalon_active = load_engine_config(avalon_dir)
        vllm = load_repo_config("engine-vllm-rocm")
        strata = load_repo_config("engine-strata-rdna3")
        # 基线 H：2 slot，双流档；基线 B：1 slot，只能测 N1。
        # 基线 I：H + -kvu（unified KV）+ cache_ram=0，仍是 2 slot / 双流档。
        self.assertEqual(avalon_h["suites"]["concurrency"]["levels"], [1, 2])
        self.assertEqual(avalon_h["limits"]["max_streams"], 2)
        self.assertEqual(avalon_h["engine_meta"]["profile"], "q8_0-q4_0-256k-2slot-mtp")
        self.assertEqual(avalon_b["suites"]["concurrency"]["levels"], [1])
        self.assertEqual(avalon_b["limits"]["max_streams"], 1)
        self.assertEqual(avalon_b["engine_meta"]["profile"], "q8_0-q4_0-256k-1slot-mtp")
        self.assertEqual(avalon_i["suites"]["concurrency"]["levels"], [1, 2])
        self.assertEqual(avalon_i["limits"]["max_streams"], 2)
        self.assertEqual(avalon_i["engine_meta"]["profile"], "q8_0-q4_0-256k-2slot-kvu-393k-mtp")
        self.assertEqual(avalon_active["_provenance"]["baseline"],
                         active_baseline_name(avalon_dir.parent))
        self.assertIn("#baselines/", avalon_h["_provenance"]["config_ref"])
        # 单请求可达上下文：H/B 非 unified → ctx/parallel = 262144；I 为 -kvu → 整池 393216
        self.assertEqual(avalon_h["limits"]["max_context"], 262144)
        self.assertEqual(avalon_b["limits"]["max_context"], 262144)
        self.assertEqual(avalon_i["limits"]["max_context"], 393216)
        for cfg in (avalon_h, avalon_b, avalon_i):
            self.assertTrue(cfg["suites"]["concurrency"]["enabled"])
            self.assertEqual(cfg["suites"]["concurrency"]["prompt_mode"], "token_ids")
            # 不变量：并发档位不能超过声明的并发上限
            self.assertLessEqual(max(cfg["suites"]["concurrency"]["levels"]),
                                 cfg["limits"]["max_streams"])
        # 除基线字段外，H/B/I 合并结果应逐字段相同
        stripped = [{k: v for k, v in public_config(c).items()
                     if k not in ("limits", "engine_meta", "suites", "_provenance")}
                    for c in (avalon_h, avalon_b, avalon_i)]
        self.assertEqual(stripped[0], stripped[1])
        self.assertEqual(stripped[0], stripped[2])
        self.assertTrue(vllm["suites"]["concurrency"]["enabled"])
        self.assertEqual(vllm["suites"]["concurrency"]["prompt_mode"], "token_ids")
        self.assertEqual(vllm["suites"]["concurrency"]["levels"], [1, 2, 4, 8, 16])
        self.assertEqual(vllm["limits"]["max_streams"], 16)
        self.assertFalse(strata["suites"]["concurrency"]["enabled"])
        self.assertIn("多流", strata["suites"]["concurrency"]["reason"])
        schema = schema_check.load_schema("eval-config.schema.json")
        for cfg in (avalon_h, avalon_b, avalon_i, vllm, strata):
            self.assertEqual(schema_check.validate(public_config(cfg), schema), [])

    def test_schema_level_concurrency_config(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tmpdir = Path(tmp.name)

        def load_variant(node: dict) -> dict:
            cfg = copy.deepcopy(load_repo_config("engine-vllm-rocm"))
            cfg["suites"]["concurrency"] = node
            path = tmpdir / "eval.json"
            path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
            return load_engine_config(path)

        # prompt_mode=token_ids is accepted by the schema and parsed by the suite
        cfg = load_variant({
            "enabled": True, "prompt_mode": "token_ids",
            "levels": [1], "prompt_tokens": [64], "npredict": 8, "repeats": 1,
        })
        self.assertEqual(concurrency._parse_suite_config(cfg)["prompt_mode"], "token_ids")

        # other prompt_mode values are rejected by the schema before any request
        with self.assertRaises(ValueError):
            load_variant({
                "enabled": True, "prompt_mode": "text_exact",
                "levels": [1], "npredict": 8,
            })

        # roles[].npredict is optional in the schema and defaults to the suite value
        cfg_roles = load_variant({
            "enabled": True, "npredict": 16,
            "roles": [
                {"name": "main", "prompt_tokens": 0, "count": 1},
                {"name": "sub", "prompt_tokens": 8, "count": 2},
            ],
        })
        parsed = concurrency._parse_suite_config(cfg_roles)
        streams = parsed["cases"][0]["streams"]
        self.assertEqual([s["npredict"] for s in streams], [16, 16, 16])
        self.assertEqual([s["label"] for s in streams], ["main", "sub1", "sub2"])

        # Strata keeps concurrency disabled with a reason at schema level
        strata = load_repo_config("engine-strata-rdna3")
        self.assertFalse(strata["suites"]["concurrency"]["enabled"])

    def test_parse_suite_config_levels(self):
        cfg = {
            "limits": {"max_context": 1000, "max_streams": 4},
            "suites": {"concurrency": {
                "enabled": True, "levels": [1, 2], "prompt_tokens": [0, 100],
                "npredict": 16, "repeats": 2,
            }},
        }
        parsed = concurrency._parse_suite_config(cfg)
        self.assertEqual(parsed["prompt_mode"], "token_ids")
        self.assertEqual(parsed["npredict"], 16)
        self.assertEqual(parsed["repeats"], 2)
        self.assertEqual([c["name"] for c in parsed["cases"]],
                         ["N1-short", "N1-p100", "N2-short", "N2-p100"])
        short_case = parsed["cases"][0]
        self.assertEqual(short_case["streams"][0]["tokens"], prompts.SHORT_PROMPT_TOKENS)
        self.assertEqual(short_case["streams"][0]["label"], "s1")
        self.assertIsNone(short_case["streams"][0]["role"])
        self.assertEqual(short_case["params"]["prompt_tokens"],
                         [prompts.SHORT_PROMPT_TOKENS])
        n2 = parsed["cases"][2]
        self.assertEqual([s["label"] for s in n2["streams"]], ["s1", "s2"])
        self.assertEqual(n2["params"]["streams"], 2)
        self.assertEqual(n2["params"]["level"], 2)
        self.assertEqual(n2["params"]["prompt_tokens"],
                         [prompts.SHORT_PROMPT_TOKENS, prompts.SHORT_PROMPT_TOKENS])

    def test_parse_suite_config_defaults_and_roles(self):
        cfg = {
            "limits": {"max_context": 1000, "max_streams": 8},
            "suites": {"concurrency": {"enabled": True, "levels": [1]}},
        }
        parsed = concurrency._parse_suite_config(cfg)
        self.assertEqual(parsed["npredict"], 256)
        self.assertEqual(parsed["repeats"], 1)
        self.assertEqual([c["name"] for c in parsed["cases"]], ["N1-short"])

        roles = [
            {"name": "main", "prompt_tokens": 0, "npredict": 4, "count": 1},
            {"name": "sub", "prompt_tokens": 8, "npredict": 2, "count": 2},
        ]
        cfg2 = {
            "limits": {"max_context": 1000, "max_streams": 8},
            "suites": {"concurrency": {
                "enabled": True, "roles": roles, "npredict": 16, "repeats": 1,
            }},
        }
        parsed2 = concurrency._parse_suite_config(cfg2)
        case = parsed2["cases"][0]
        self.assertEqual(case["name"], "roles-mainx1+subx2")
        self.assertEqual([s["label"] for s in case["streams"]], ["main", "sub1", "sub2"])
        self.assertEqual([s["role"] for s in case["streams"]], ["main", "sub", "sub"])
        self.assertEqual([s["tokens"] for s in case["streams"]],
                         [prompts.SHORT_PROMPT_TOKENS, 8, 8])
        self.assertEqual([s["npredict"] for s in case["streams"]], [4, 2, 2])
        self.assertEqual(case["params"]["streams"], 3)
        self.assertEqual(case["params"]["roles"][0]["prompt_tokens"],
                         prompts.SHORT_PROMPT_TOKENS)

    def test_parse_suite_config_validation_errors(self):
        def base(**node):
            body = {"enabled": True, "levels": [1], "npredict": 8}
            body.update(node)
            return {
                "limits": {"max_context": 1000, "max_streams": 2},
                "suites": {"concurrency": body},
            }

        bad_configs = [
            ("missing", {"limits": {}, "suites": {}}),
            ("prompt_mode", base(prompt_mode="text_exact")),
            ("levels_empty", base(levels=[])),
            ("levels_dup", base(levels=[1, 1])),
            ("levels_zero", base(levels=[0])),
            ("levels_bool", base(levels=[True])),
            ("pt_neg", base(prompt_tokens=[-1])),
            ("pt_dup", base(prompt_tokens=[0, 0])),
            ("npredict_zero", base(npredict=0)),
            ("repeats_zero", base(repeats=0)),
            ("over_streams", base(levels=[1, 4])),
            ("over_context", base(levels=[1], prompt_tokens=[1000], npredict=8)),
            ("roles_empty", base(roles=[])),
            ("roles_dup", base(roles=[
                {"name": "a", "prompt_tokens": 0, "npredict": 4, "count": 1},
                {"name": "a", "prompt_tokens": 0, "npredict": 4, "count": 1},
            ])),
            ("roles_count_zero", base(roles=[
                {"name": "a", "prompt_tokens": 0, "npredict": 4, "count": 0},
            ])),
            ("roles_over_context", base(roles=[
                {"name": "a", "prompt_tokens": 1000, "npredict": 8, "count": 1},
            ])),
            ("roles_over_streams", base(roles=[
                {"name": "a", "prompt_tokens": 0, "npredict": 4, "count": 3},
            ])),
        ]
        for label, cfg in bad_configs:
            with self.subTest(label=label):
                if label == "over_streams":
                    cfg["limits"]["max_streams"] = 2
                with self.assertRaises(ValueError):
                    concurrency._parse_suite_config(cfg)

    def test_metric_and_prompt_additions(self):
        self.assertEqual(metrics.METRIC_DIGITS["aggregate_tok_s"], 1)
        self.assertEqual(metrics.METRIC_DIGITS["aggregate_prefill_tok_s"], 1)
        self.assertEqual(metrics.METRIC_DIGITS["per_stream_tok_s"], 1)
        self.assertEqual(metrics.METRIC_DIGITS["latency_mean_s"], 3)
        self.assertEqual(metrics.METRIC_DIGITS["latency_max_s"], 3)
        self.assertEqual(metrics.CONCURRENCY_BATCH_FIELDS, (
            "aggregate_tok_s", "aggregate_prefill_tok_s", "per_stream_tok_s",
            "latency_mean_s", "latency_max_s",
        ))
        self.assertEqual(prompts.SHORT_PROMPT_TOKENS, 50)
        seeds = {
            prompts.concurrency_seed(case_index, trial, stream)
            for case_index in range(2) for trial in range(2) for stream in range(4)
        }
        self.assertEqual(len(seeds), 16)
        self.assertEqual(prompts.concurrency_seed(0, 0, 0), 5001)

    def test_adapter_capability_declarations(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        key_file = Path(tmp.name) / "api-key"
        key_file.write_text("test-key\n", encoding="utf-8")
        for engine, supported in (("engine-llamaccp-avalon", True), ("engine-vllm-rocm", True),
                                  ("engine-strata-rdna3", False)):
            cfg = copy.deepcopy(load_repo_config(engine))
            cfg["endpoint"]["base_url"] = "http://127.0.0.1:9"
            cfg["endpoint"]["api_key_file"] = str(key_file)
            client = HttpClient(cfg["endpoint"]["base_url"], api_key="test-key")
            adapter = create_adapter(cfg, client)
            with self.subTest(engine=engine):
                if supported:
                    adapter.validate_concurrency_config({"prompt_mode": "token_ids"})
                    with self.assertRaises(ValueError):
                        adapter.validate_concurrency_config({"prompt_mode": "text_exact"})
                    self.assertTrue(adapter.concurrency_no_cache_method)
                    self.assertTrue(adapter.concurrency_metric_source)
                else:
                    with self.assertRaises(ValueError) as ctx:
                        adapter.validate_concurrency_config({"prompt_mode": "token_ids"})
                    self.assertIn("does not support the concurrency suite", str(ctx.exception))


class ConcurrencyAvalonTests(ConcurrencyTestBase):
    def test_only_configured_levels_and_metrics(self):
        state = make_conc_state()
        state["stream_delay_s"] = 0.05
        with ConcFakeServerContext(state) as srv:
            cfg = self.config_for(
                "engine-llamaccp-avalon", srv.base_url,
                levels=[1, 2], prompt_tokens=[64], npredict=8, repeats=1, warmup=True,
            )
            summary, rows, _ = self.run_and_validate(cfg, "engine-llamaccp-avalon")
        self.assertTrue(summary["checks"]["passed"], summary["checks"]["failed"])
        self.assertEqual([c["case"] for c in summary["cases"]], ["N1-p64", "N2-p64"])
        self.assertEqual(summary["protocol"]["prompt_mode"], "token_ids")
        self.assertTrue(summary["protocol"]["warmup"])
        self.assertEqual(summary["protocol"]["no_cache"]["method"],
                         "cache_prompt_false+random_token_ids")
        self.assertTrue(summary["protocol"]["no_cache"]["verified"])
        metric_source = summary["protocol"]["metric_source"]
        self.assertEqual(metric_source["prefill_tok_s"], "timings")
        self.assertEqual(metric_source["decode_tok_s"], "timings")
        self.assertEqual(metric_source["e2e_tok_s"], "client")
        self.assertEqual(metric_source["aggregate_tok_s"], "client")
        self.assertEqual(metric_source["per_stream_tok_s"], "derived")
        self.assertEqual(metric_source["latency_max_s"], "client")
        engine_meta = summary["run"]["engine"]
        self.assertEqual(engine_meta["max_context"], 393216)
        self.assertEqual(engine_meta["quant"], "IQ4K")

        # row order: per batch N request rows then one batch-summary row
        self.assertEqual(
            [(r["kind"], r["case"], r["name"] if r["kind"] == "request" else None)
             for r in rows],
            [
                ("request", "N1-p64", "N1-p64-r0-s1"),
                ("batch-summary", "N1-p64", None),
                ("request", "N2-p64", "N2-p64-r0-s1"),
                ("request", "N2-p64", "N2-p64-r0-s2"),
                ("batch-summary", "N2-p64", None),
            ],
        )
        for row in rows:
            if row["kind"] == "request":
                self.assertEqual(row["suite"], "concurrency")
                self.assertEqual(row["input_tokens_target"], 64)
                self.assertEqual(row["prompt_tokens_sent"], 64)
                self.assertEqual(row["prompt_n"], 64)
                self.assertEqual(row["cache_n"], 0)
                self.assertTrue(row["no_cache_verified"])
                self.assertEqual(row["predicted_n"], 8)
                self.assertEqual(row["prefill_ms"], 100)
                self.assertEqual(row["decode_ms"], 500)
                self.assertEqual(row["prefill_tok_s"], 640.0)
                self.assertEqual(row["decode_tok_s"], 16.0)
                self.assertTrue(row["checks"]["passed"])
                self.assertIsNone(row["error"])
                self.assertNotIn("text", row)
            else:
                self.assertEqual(row["suite"], "concurrency")
                self.assertEqual(row["ok"], f"{row['streams']}/{row['streams']}")
                self.assertIsNone(row["error"])
                self.assertGreater(row["wall_s"], 0.0)

        batches = [r for r in rows if r["kind"] == "batch-summary"]
        self.assertEqual(batches[0]["streams"], 1)
        self.assertEqual(batches[0]["slot_ids"], [0])
        self.assertEqual(batches[1]["streams"], 2)
        self.assertEqual(sorted(batches[1]["slot_ids"]), [0, 1])
        self.assertGreaterEqual(batches[1]["wall_s"], 0.04)
        self.assertEqual(batches[1]["prompt_tokens_total"], 128)
        self.assertEqual(batches[1]["predicted_total"], 16)
        self.assertGreater(batches[1]["aggregate_tok_s"], 0.0)
        self.assertGreater(batches[1]["per_stream_tok_s"], 0.0)
        self.assertGreater(batches[1]["aggregate_prefill_tok_s"], 0.0)
        self.assertIsNotNone(batches[1]["latency_mean_s"])
        self.assertIsNotNone(batches[1]["latency_max_s"])
        self.assertLessEqual(batches[1]["latency_mean_s"], batches[1]["latency_max_s"])

        n2 = summary["cases"][1]
        self.assertEqual(n2["checks"], {"passed": 1, "total": 1})
        self.assertEqual(n2["params"]["streams"], 2)
        self.assertEqual(n2["params"]["prompt_tokens"], [64, 64])
        stats = n2["stats"]
        for field in ("aggregate_tok_s", "aggregate_prefill_tok_s", "per_stream_tok_s",
                      "latency_mean_s", "latency_max_s"):
            self.assertIn(field, stats)
            self.assertEqual(stats[field]["n"], 1)
        for field in ("prefill_tok_s", "decode_tok_s", "e2e_tok_s", "ttft_s", "client_wall_s"):
            self.assertIn(field, stats)
            self.assertEqual(stats[field]["n"], 2)
        self.assertEqual(stats["prefill_tok_s"]["median"], 640.0)
        self.assertEqual(stats["decode_tok_s"]["median"], 16.0)

        posts = [r for r in state["requests"]
                 if r["method"] == "POST" and r["path"] == "/completion"]
        warmups = [r for r in posts if r["body"].get("stream") is False]
        trials = [r for r in posts if r["body"].get("stream") is True]
        self.assertEqual(len(warmups), 1)
        self.assertEqual(len(trials), 3)
        prompts_sent = []
        for req in trials:
            body = req["body"]
            self.assertFalse(body["cache_prompt"])
            self.assertEqual(body["temperature"], 0.0)
            self.assertEqual(body["seed"], 42)
            self.assertTrue(body["ignore_eos"])
            self.assertEqual(body["n_predict"], 8)
            self.assertEqual(len(body["prompt"]), 64)
            prompts_sent.append(tuple(body["prompt"]))
        self.assertEqual(len(set(prompts_sent)), 3)
        self.assertEqual(len({p[:4] for p in prompts_sent}), 3)

    def test_true_concurrency_across_repeats(self):
        state = make_conc_state()
        state["stream_delay_s"] = 0.15
        with ConcFakeServerContext(state) as srv:
            cfg = self.config_for(
                "engine-llamaccp-avalon", srv.base_url,
                levels=[2], prompt_tokens=[64], npredict=8, repeats=2,
            )
            summary, rows, _ = self.run_and_validate(cfg, "engine-llamaccp-avalon")
        self.assertTrue(summary["checks"]["passed"], summary["checks"]["failed"])
        self.assertGreaterEqual(state["max_active"], 2)
        batches = [r for r in rows if r["kind"] == "batch-summary"]
        self.assertEqual(len(batches), 2)
        for batch in batches:
            self.assertEqual(batch["ok"], "2/2")
            self.assertEqual(sorted(batch["slot_ids"]), [0, 1])
            self.assertGreaterEqual(batch["wall_s"], 0.14)
        stats = summary["cases"][0]["stats"]
        self.assertEqual(stats["aggregate_tok_s"]["n"], 2)
        self.assertEqual(stats["latency_max_s"]["n"], 2)
        self.assertEqual(stats["prefill_tok_s"]["n"], 4)
        self.assertEqual(summary["cases"][0]["checks"], {"passed": 2, "total": 2})

    def test_sampler_fields_assigned_to_every_stream_row(self):
        card_dir = self.tmpdir / "card0" / "device"
        card_dir.mkdir(parents=True)
        (card_dir / "mem_info_vram_used").write_text(str(2 * 2 ** 30), encoding="ascii")
        (card_dir / "mem_info_vram_total").write_text(str(8 * 2 ** 30), encoding="ascii")
        meminfo = self.tmpdir / "meminfo"
        meminfo.write_text("MemTotal: 100 kB\nMemAvailable: 1048576 kB\n", encoding="ascii")
        state = make_conc_state()
        with mock.patch.object(sampler_module, "VRAM_GLOB",
                               str(card_dir / "mem_info_vram_used")), \
                mock.patch.object(sampler_module, "MEMINFO_PATH", str(meminfo)), \
                ConcFakeServerContext(state) as srv:
            cfg = self.config_for(
                "engine-llamaccp-avalon", srv.base_url,
                levels=[2], prompt_tokens=[64], npredict=8, repeats=1, max_streams=2,
            )
            summary, rows, _ = self.run_and_validate(cfg, "engine-llamaccp-avalon")
        self.assertTrue(summary["checks"]["passed"], summary["checks"]["failed"])
        req_rows = [r for r in rows if r["kind"] == "request"]
        batch = rows[-1]
        self.assertEqual(len(req_rows), 2)
        for row in req_rows:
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
        for key in ("vram_before_bytes", "vram_peak_bytes", "vram_total_bytes",
                    "vram_cards", "mem_available_before_bytes", "mem_available_min_bytes"):
            self.assertNotIn(key, batch)
        stats = summary["cases"][0]["stats"]
        self.assertEqual(stats["vram_peak_gib"]["median"], 2.0)
        self.assertEqual(stats["vram_total_gib"]["median"], 8.0)
        self.assertEqual(stats["mem_avail_min_gib"]["median"], 1.0)
        self.assertEqual(stats["vram_before_gib"]["median"], 2.0)
        self.assertEqual(stats["vram_peak_delta_gib"]["median"], 0.0)
        self.assertEqual(stats["mem_avail_before_gib"]["median"], 1.0)
        self.assertEqual(stats["mem_avail_drop_gib"]["median"], 0.0)
        self.assertEqual(stats["vram_peak_gib"]["n"], 2)

    def test_preflight_and_limit_errors(self):
        state = make_conc_state()
        state["props"]["total_slots"] = 1
        with ConcFakeServerContext(state) as srv:
            cfg = self.config_for(
                "engine-llamaccp-avalon", srv.base_url,
                levels=[1, 2], prompt_tokens=[64], npredict=8, max_streams=2,
            )
            with self.assertRaises(RuntimeError) as ctx:
                concurrency.run_concurrency(cfg, "engine-llamaccp-avalon/20261224-0000-drift", "drift")
            self.assertIn("total_slots=1", str(ctx.exception))
            self.assertIn("max_streams=2", str(ctx.exception))
            self.assertFalse(
                [r for r in state["requests"] if r["path"] == "/completion"]
            )

        state2 = make_conc_state()
        state2["props"] = {"n_ctx": 262144, "n_vocab": 151936}
        with ConcFakeServerContext(state2) as srv:
            cfg = self.config_for("engine-llamaccp-avalon", srv.base_url,
                                  levels=[1], prompt_tokens=[64], npredict=8)
            with self.assertRaises(RuntimeError) as ctx:
                concurrency.run_concurrency(cfg, "engine-llamaccp-avalon/20261224-0001-props", "props")
            self.assertIn("total_slots", str(ctx.exception))

        state3 = make_conc_state()
        state3["props_status"] = 500
        with ConcFakeServerContext(state3) as srv:
            cfg = self.config_for("engine-llamaccp-avalon", srv.base_url,
                                  levels=[1], prompt_tokens=[64], npredict=8)
            with self.assertRaises(RuntimeError) as ctx:
                concurrency.run_concurrency(cfg, "engine-llamaccp-avalon/20261224-0002-p500", "p500")
            self.assertIn("GET /props HTTP 500", str(ctx.exception))
            self.assertNotIn("SECRET-BODY-TEXT", str(ctx.exception))

        state4 = make_conc_state()
        with ConcFakeServerContext(state4) as srv:
            cfg = self.config_for(
                "engine-llamaccp-avalon", srv.base_url,
                levels=[1, 4], prompt_tokens=[64], npredict=8, max_streams=2,
            )
            with self.assertRaises(ValueError) as ctx:
                concurrency.run_concurrency(cfg, "engine-llamaccp-avalon/20261224-0003-cap", "cap")
            self.assertIn("exceeds limits.max_streams", str(ctx.exception))
            self.assertEqual(state4["requests"], [])

    def test_failure_modes(self):
        scenarios = [
            ("http_error", {"mode": "http_error"}, "HTTP 500"),
            ("non_sse", {"mode": "non_sse"}, "expected SSE stream"),
            ("cache_hit", {"cache_n": 5}, "exact_input_pass"),
            ("short_output", {"output_override": 4}, "output_length_pass"),
            ("missing_timings", {"mode": "missing_timings"}, "timings"),
            ("no_final", {"mode": "no_final"}, "stop=true"),
            ("error_event", {"mode": "error_event"}, "stream boom"),
        ]
        for label, overrides, expected in scenarios:
            with self.subTest(label=label):
                state = make_conc_state()
                state["avalon"].update(overrides)
                with ConcFakeServerContext(state) as srv:
                    cfg = self.config_for(
                        "engine-llamaccp-avalon", srv.base_url,
                        levels=[2], prompt_tokens=[64], npredict=8, repeats=1, max_streams=2,
                    )
                    summary, rows, _ = self.run_and_validate(
                        cfg, "engine-llamaccp-avalon", tag=label
                    )
                self.assertFalse(summary["checks"]["passed"])
                self.assertEqual(summary["checks"]["failed"], ["N2-p64/r0"])
                self.assertEqual(summary["cases"][0]["checks"], {"passed": 0, "total": 1})
                self.assertEqual(summary["cases"][0]["stats"], {})
                batch = rows[-1]
                self.assertEqual(batch["kind"], "batch-summary")
                self.assertEqual(batch["ok"], "0/2")
                self.assertIsNotNone(batch["error"])
                request_rows = [r for r in rows if r["kind"] == "request"]
                for row in request_rows:
                    self.assertFalse(row["checks"]["passed"])
                    self.assertIn(expected, row["error"])
                if label in ("http_error", "non_sse"):
                    for row in request_rows:
                        self.assertNotIn("SECRET-BODY-TEXT", row["error"])
                        self.assertNotIn("boom", row["error"])
                    self.assertNotIn("SECRET-BODY-TEXT", batch["error"])
                if label == "cache_hit":
                    self.assertFalse(request_rows[0]["no_cache_verified"])
                    self.assertEqual(request_rows[0]["cache_n"], 5)
                    self.assertTrue(request_rows[0]["checks"]["retrieval_pass"])
                if label == "short_output":
                    self.assertEqual(request_rows[0]["predicted_n"], 4)
                    self.assertTrue(request_rows[0]["checks"]["exact_input_pass"])

    def test_prepare_failure_aborts_batch_without_workers(self):
        from eval.harness.adapters import LlamacppAdapter

        original = LlamacppAdapter.prepare_concurrency_prompt

        def flaky_prepare(self, target, stream_index, stream_tag, seed, npredict):
            if stream_index == 1:
                raise RuntimeError("prepare boom")
            return original(self, target, stream_index, stream_tag, seed, npredict)

        state = make_conc_state()
        with ConcFakeServerContext(state) as srv:
            cfg = self.config_for(
                "engine-llamaccp-avalon", srv.base_url,
                levels=[2], prompt_tokens=[64], npredict=8, repeats=1, max_streams=2,
            )
            with mock.patch.object(
                LlamacppAdapter, "prepare_concurrency_prompt", flaky_prepare
            ):
                summary, rows, _ = self.run_and_validate(
                    cfg, "engine-llamaccp-avalon", tag="prepare-fail"
                )
        self.assertEqual(self.stream_posts(state, "/completion"), [])
        self.assertFalse(summary["checks"]["passed"])
        self.assertEqual(summary["checks"]["failed"], ["N2-p64/r0"])
        self.assertEqual(summary["cases"][0]["stats"], {})
        req_rows = [r for r in rows if r["kind"] == "request"]
        self.assertEqual(len(req_rows), 2)
        for row in req_rows:
            self.assertFalse(row["checks"]["passed"])
            self.assertIn("prepare_prompt failed", row["error"])
        batch = rows[-1]
        self.assertEqual(batch["ok"], "0/2")
        self.assertEqual(batch["wall_s"], 0.0)
        self.assertEqual(batch["aggregate_tok_s"], 0.0)
        self.assertEqual(batch["per_stream_tok_s"], 0.0)
        self.assertIsNone(batch["aggregate_prefill_tok_s"])
        self.assertIsNone(batch["latency_mean_s"])
        self.assertIsNone(batch["latency_max_s"])
        self.assertIsNone(batch["slot_ids"])
        self.assertIn("prepare boom", batch["error"])
        self.assertIn("s1:", batch["error"])
        self.assertIn("s2:", batch["error"])

    def test_partial_stream_failure(self):
        target_tokens = prompts.random_token_ids(
            64, prompts.concurrency_seed(0, 0, 1), prompts.DEFAULT_VOCAB_SIZE
        )
        other_tokens = prompts.random_token_ids(
            64, prompts.concurrency_seed(0, 0, 0), prompts.DEFAULT_VOCAB_SIZE
        )
        if target_tokens[0] == other_tokens[0]:
            self.skipTest("deterministic seed collision; cannot isolate one stream")
        state = make_conc_state()
        state["fail_first_token"] = target_tokens[0]
        with ConcFakeServerContext(state) as srv:
            cfg = self.config_for(
                "engine-llamaccp-avalon", srv.base_url,
                levels=[2], prompt_tokens=[64], npredict=8, repeats=1, max_streams=2,
            )
            summary, rows, _ = self.run_and_validate(cfg, "engine-llamaccp-avalon", tag="partial")
        self.assertFalse(summary["checks"]["passed"])
        self.assertEqual(summary["checks"]["failed"], ["N2-p64/r0"])
        self.assertEqual(summary["cases"][0]["checks"], {"passed": 0, "total": 1})
        self.assertEqual(summary["cases"][0]["stats"], {})
        req_rows = {r["name"]: r for r in rows if r["kind"] == "request"}
        self.assertTrue(req_rows["N2-p64-r0-s1"]["checks"]["passed"])
        self.assertFalse(req_rows["N2-p64-r0-s2"]["checks"]["passed"])
        self.assertIn("HTTP 500", req_rows["N2-p64-r0-s2"]["error"])
        batch = rows[-1]
        self.assertEqual(batch["ok"], "1/2")
        self.assertIn("s2:", batch["error"])
        self.assertNotIn("s1:", batch["error"])
        self.assertEqual(batch["error"].count("s2:"), 1)


class ConcurrencyVllmTests(ConcurrencyTestBase):
    def test_client_metrics_without_metrics_polling(self):
        state = make_conc_state()
        state["stream_delay_s"] = 0.15
        with ConcFakeServerContext(state) as srv:
            cfg = self.config_for(
                "engine-vllm-rocm", srv.base_url,
                levels=[1, 2], prompt_tokens=[64], npredict=8, repeats=1, warmup=True,
            )
            summary, rows, _ = self.run_and_validate(cfg, "engine-vllm-rocm")
        self.assertTrue(summary["checks"]["passed"], summary["checks"]["failed"])
        self.assertGreaterEqual(state["max_active"], 2)
        # concurrency never polls /metrics (or /props)
        self.assertEqual([r for r in state["requests"] if r["method"] == "GET"], [])
        self.assertEqual(summary["protocol"]["no_cache"]["method"],
                         "cache_salt+random_token_ids")
        self.assertTrue(summary["protocol"]["no_cache"]["verified"])
        metric_source = summary["protocol"]["metric_source"]
        self.assertEqual(metric_source["e2e_tok_s"], "client")
        self.assertEqual(metric_source["aggregate_tok_s"], "client")
        self.assertEqual(metric_source["per_stream_tok_s"], "derived")
        self.assertNotIn("prefill_tok_s", metric_source)
        self.assertNotIn("decode_tok_s", metric_source)
        self.assertEqual(summary["run"]["engine"]["quant"], "AWQ-W4A16")
        self.assertEqual(summary["run"]["engine"]["max_context"], 307200)

        posts = [r for r in state["requests"] if r["path"] == "/v1/completions"]
        warmups = [r for r in posts if r["body"].get("stream") is not True]
        trials = [r for r in posts if r["body"].get("stream") is True]
        self.assertEqual(len(warmups), 1)
        self.assertEqual(len(trials), 3)
        salts = set()
        prompts_sent = set()
        for req in trials:
            body = req["body"]
            self.assertTrue(body["ignore_eos"])
            self.assertEqual(body["temperature"], 0)
            self.assertEqual(body["seed"], 42)
            self.assertEqual(body["max_tokens"], 8)
            self.assertEqual(body["stream_options"], {"include_usage": True})
            self.assertRegex(body["cache_salt"], r"^[0-9a-f]{32}$")
            salts.add(body["cache_salt"])
            self.assertEqual(len(body["prompt"]), 64)
            prompts_sent.add(tuple(body["prompt"]))
        self.assertEqual(len(salts), 3)
        self.assertEqual(len(prompts_sent), 3)

        request_rows = [r for r in rows if r["kind"] == "request"]
        self.assertEqual(len(request_rows), 3)
        for row in request_rows:
            self.assertIsNone(row["prefill_ms"])
            self.assertIsNone(row["decode_ms"])
            self.assertIsNone(row["prefill_tok_s"])
            self.assertIsNone(row["decode_tok_s"])
            self.assertIsNone(row["draft_n"])
            self.assertEqual(row["cache_n"], 0)
            self.assertTrue(row["no_cache_verified"])
            self.assertEqual(row["prompt_n"], 64)
            self.assertEqual(row["predicted_n"], 8)
            self.assertIsNotNone(row["e2e_tok_s"])
            self.assertIsNotNone(row["client_wall_s"])
            self.assertIsNotNone(row["ttft_s"])
            self.assertTrue(row["checks"]["passed"])
            self.assertIsNone(row["error"])

        batches = [r for r in rows if r["kind"] == "batch-summary"]
        self.assertEqual(len(batches), 2)
        self.assertIsNone(batches[0]["slot_ids"])
        self.assertIsNone(batches[1]["slot_ids"])
        self.assertEqual(batches[1]["ok"], "2/2")
        self.assertGreaterEqual(batches[1]["wall_s"], 0.14)
        self.assertGreater(batches[1]["aggregate_tok_s"], 0.0)
        self.assertGreater(batches[1]["per_stream_tok_s"], 0.0)
        self.assertGreater(batches[1]["aggregate_prefill_tok_s"], 0.0)
        self.assertIsNotNone(batches[1]["latency_mean_s"])
        self.assertIsNotNone(batches[1]["latency_max_s"])
        self.assertEqual(batches[1]["prompt_tokens_total"], 128)
        self.assertEqual(batches[1]["predicted_total"], 16)

        n2_stats = summary["cases"][1]["stats"]
        for field in ("aggregate_tok_s", "aggregate_prefill_tok_s", "per_stream_tok_s",
                      "latency_mean_s", "latency_max_s", "e2e_tok_s", "ttft_s",
                      "client_wall_s"):
            self.assertIn(field, n2_stats)
        for field in ("prefill_tok_s", "decode_tok_s", "decode_step_tok_s",
                      "draft_accept_rate", "mean_accept_len"):
            self.assertNotIn(field, n2_stats)

    def test_failure_modes(self):
        scenarios = [
            ("http_error", {"mode": "http_error"}, "HTTP 500"),
            ("non_sse", {"mode": "non_sse"}, "expected SSE stream"),
            ("cached_tokens", {"cached_tokens": 5}, "exact_input_pass"),
            ("missing_details", {"include_cached_details": False}, "no_cache_verified=None"),
            ("short_output", {"completion_override": 4}, "output_length_pass"),
            ("no_usage", {"mode": "no_usage"}, "usage"),
            ("no_terminate", {"mode": "no_terminate"}, "finish_reason"),
            ("error_event", {"mode": "error_event"}, "stream boom"),
        ]
        for label, overrides, expected in scenarios:
            with self.subTest(label=label):
                state = make_conc_state()
                state["vllm"].update(overrides)
                with ConcFakeServerContext(state) as srv:
                    cfg = self.config_for(
                        "engine-vllm-rocm", srv.base_url,
                        levels=[2], prompt_tokens=[64], npredict=8, repeats=1,
                    )
                    summary, rows, _ = self.run_and_validate(
                        cfg, "engine-vllm-rocm", tag=label
                    )
                self.assertFalse(summary["checks"]["passed"])
                self.assertEqual(summary["checks"]["failed"], ["N2-p64/r0"])
                self.assertEqual(summary["cases"][0]["stats"], {})
                batch = rows[-1]
                self.assertEqual(batch["ok"], "0/2")
                request_rows = [r for r in rows if r["kind"] == "request"]
                for row in request_rows:
                    self.assertFalse(row["checks"]["passed"])
                    self.assertIn(expected, row["error"])
                if label in ("http_error", "non_sse"):
                    for row in request_rows:
                        self.assertNotIn("SECRET-BODY-TEXT", row["error"])
                        self.assertNotIn("boom", row["error"])
                self.assertEqual([r for r in state["requests"] if r["method"] == "GET"], [])
                if label == "cached_tokens":
                    self.assertEqual(request_rows[0]["cache_n"], 5)
                    self.assertFalse(request_rows[0]["no_cache_verified"])
                if label == "missing_details":
                    self.assertIsNone(request_rows[0]["no_cache_verified"])

    def test_partial_stream_failure(self):
        target_tokens = prompts.random_token_ids(
            64, prompts.concurrency_seed(0, 0, 1), prompts.DEFAULT_VOCAB_SIZE
        )
        other_tokens = prompts.random_token_ids(
            64, prompts.concurrency_seed(0, 0, 0), prompts.DEFAULT_VOCAB_SIZE
        )
        if target_tokens[0] == other_tokens[0]:
            self.skipTest("deterministic seed collision; cannot isolate one stream")
        state = make_conc_state()
        state["fail_first_token"] = target_tokens[0]
        with ConcFakeServerContext(state) as srv:
            cfg = self.config_for(
                "engine-vllm-rocm", srv.base_url,
                levels=[2], prompt_tokens=[64], npredict=8, repeats=1,
            )
            summary, rows, _ = self.run_and_validate(cfg, "engine-vllm-rocm", tag="partial")
        self.assertFalse(summary["checks"]["passed"])
        req_rows = {r["name"]: r for r in rows if r["kind"] == "request"}
        self.assertTrue(req_rows["N2-p64-r0-s1"]["checks"]["passed"])
        self.assertFalse(req_rows["N2-p64-r0-s2"]["checks"]["passed"])
        batch = rows[-1]
        self.assertEqual(batch["ok"], "1/2")
        self.assertIn("s2:", batch["error"])


class ConcurrencyDisabledAndCliTests(ConcurrencyTestBase):
    def test_strata_disabled_config_rejected_by_cli(self):
        cfg = copy.deepcopy(load_repo_config("engine-strata-rdna3"))
        cfg["endpoint"]["api_key_file"] = str(self.key_file)
        cfg_path = self.tmpdir / "strata-eval.json"
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        out_dir = self.tmpdir / "strata-out"
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = cli_main([
                "run-local", "--config", str(cfg_path), "--suite", "concurrency",
                "--run-id", "engine-strata-rdna3/20261224-0000-concurrency",
                "--tag", "concurrency", "--out-dir", str(out_dir),
            ])
        self.assertEqual(code, 1)
        self.assertIn("Strata 暂不支持多流", err.getvalue())
        self.assertFalse(out_dir.exists())

    def test_strata_forced_enabled_rejected(self):
        state = make_conc_state()
        with ConcFakeServerContext(state) as srv:
            cfg = self.config_for(
                "engine-strata-rdna3", srv.base_url,
                levels=[1, 2], prompt_tokens=[64], npredict=8, enabled=True,
            )
            with self.assertRaises(ValueError) as ctx:
                concurrency.run_concurrency(
                    cfg, "engine-strata-rdna3/20261224-0001-forced", "forced"
                )
            self.assertIn("does not support the concurrency suite", str(ctx.exception))
            self.assertEqual(state["requests"], [])

            cfg_path = self.tmpdir / "strata-forced.json"
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = cli_main([
                    "run-local", "--config", str(cfg_path), "--suite", "concurrency",
                    "--run-id", "engine-strata-rdna3/20261224-0002-forced",
                    "--tag", "forced", "--out-dir", str(self.tmpdir / "forced-out"),
                ])
            self.assertEqual(code, 1)
            self.assertIn("does not support the concurrency suite", err.getvalue())
            self.assertEqual(state["requests"], [])

    def test_cli_run_local_concurrency_exit_codes(self):
        state = make_conc_state()
        with ConcFakeServerContext(state) as srv:
            cfg = self.config_for(
                "engine-llamaccp-avalon", srv.base_url,
                levels=[1, 2], prompt_tokens=[64], npredict=8, repeats=1,
            )
            cfg_path = self.tmpdir / "avalon-eval.json"
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            out_ok = self.tmpdir / "ok"
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = cli_main([
                    "run-local", "--config", str(cfg_path), "--suite", "concurrency",
                    "--run-id", "engine-llamaccp-avalon/20261224-0000-concurrency",
                    "--tag", "concurrency", "--out-dir", str(out_ok),
                ])
            self.assertEqual(code, 0)
            text = out.getvalue()
            self.assertIn("[PASS] N2-p64-r0 batch streams=2 ok=2/2", text)
            self.assertIn("checks: 2/2 passed", text)
            self.assertTrue((out_ok / "summary.json").is_file())

            # non-empty output directory rejected
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = cli_main([
                    "run-local", "--config", str(cfg_path), "--suite", "concurrency",
                    "--run-id", "engine-llamaccp-avalon/20261224-0001-concurrency",
                    "--tag", "concurrency", "--out-dir", str(out_ok),
                ])
            self.assertEqual(code, 1)
            self.assertIn("not empty", err.getvalue())

            # failing batch -> exit 2 with results still written
            state["avalon"]["output_override"] = 4
            out_bad = self.tmpdir / "bad"
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = cli_main([
                    "run-local", "--config", str(cfg_path), "--suite", "concurrency",
                    "--run-id", "engine-llamaccp-avalon/20261224-0002-bad",
                    "--tag", "bad", "--out-dir", str(out_bad),
                ])
            self.assertEqual(code, 2)
            self.assertIn("[FAIL] N2-p64-r0 batch streams=2 ok=0/2", out.getvalue())
            bad_summary = json.loads((out_bad / "summary.json").read_text(encoding="utf-8"))
            self.assertFalse(bad_summary["checks"]["passed"])
            self.assertEqual(bad_summary["checks"]["failed"], ["N1-p64/r0", "N2-p64/r0"])

    def test_warmup_failure_exits_1_without_results(self):
        state = make_conc_state()
        state["warmup_fail"] = True
        with ConcFakeServerContext(state) as srv:
            cfg = self.config_for(
                "engine-llamaccp-avalon", srv.base_url,
                levels=[1], prompt_tokens=[64], npredict=8, repeats=1, max_streams=2,
            )
            cfg_path = self.tmpdir / "avalon-warmup.json"
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            out_dir = self.tmpdir / "warmup-out"
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = cli_main([
                    "run-local", "--config", str(cfg_path), "--suite", "concurrency",
                    "--run-id", "engine-llamaccp-avalon/20261224-0003-warmup",
                    "--tag", "warmup", "--out-dir", str(out_dir),
                ])
        self.assertEqual(code, 1)
        self.assertIn("warmup", err.getvalue())
        self.assertFalse(out_dir.exists())
        posts = [r for r in state["requests"] if r["path"] == "/completion"]
        self.assertEqual(len(posts), 1)
        self.assertIs(posts[0]["body"].get("stream"), False)


class SyncEvalConfigTests(unittest.TestCase):
    """sync-eval-config.py：按 llm.conf 的 (ctx_size, parallel_slots) 指纹选中唯一基线 overlay。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tmpdir = Path(self.tmp.name)
        self.conf = self.tmpdir / "llm.conf"
        self.bdir = self.tmpdir / "baselines"
        self.bdir.mkdir()
        self.conf.write_text("ctx_size=524288\nparallel_slots=4\n", encoding="utf-8")
        # 与仓库 H 基线的格式一致（内联 levels / limits），但 slots 声明成 4 -> 2，便于断言"只改一行"
        self.overlay_text = (
            '{\n'
            '  "schema": "llm-eval-baseline/v1",\n'
            '  "baseline": "X",\n'
            '  "limits": {\n'
            '    "max_context": 131072,\n'
            '    "max_streams": 2\n'
            '  },\n'
            '  "suites": {\n'
            '    "concurrency": {\n'
            '      "levels": [1, 2]\n'
            '    }\n'
            '  },\n'
            '  "llm_conf": {\n'
            '    "file": "engine-x/config/llm.conf",\n'
            '    "ctx_size": 524288,\n'
            '    "parallel_slots": 4\n'
            '  }\n'
            '}\n'
        )
        self.overlay = self.bdir / "X.json"
        self.overlay.write_text(self.overlay_text, encoding="utf-8", newline="\n")

    def run_sync(self):
        return subprocess.run(
            [sys.executable, str(SYNC_SCRIPT),
             "--conf", str(self.conf), "--baselines-dir", str(self.bdir)],
            capture_output=True, text=True, encoding="utf-8", timeout=60,
        )

    def active(self) -> str | None:
        marker = self.bdir / "active"
        return marker.read_text(encoding="utf-8").strip() if marker.is_file() else None

    def test_sync_updates_only_max_streams(self):
        proc = self.run_sync()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("synced", proc.stdout)
        updated = json.loads(self.overlay.read_text(encoding="utf-8"))
        self.assertEqual(updated["limits"]["max_streams"], 4)
        self.assertEqual(updated["limits"]["max_context"], 131072)
        self.assertEqual(updated["suites"]["concurrency"]["levels"], [1, 2])
        self.assertEqual(updated["llm_conf"], json.loads(self.overlay_text)["llm_conf"])
        self.assertEqual(self.active(), "X")
        raw = self.overlay.read_bytes()
        self.assertNotIn(b"\r\n", raw)
        # 只改 max_streams 一行；其他行的排版（内联 levels）保持原样
        old_lines = self.overlay_text.splitlines()
        new_lines = raw.decode("utf-8").splitlines()
        self.assertEqual(len(new_lines), len(old_lines))
        diff = [(a, b) for a, b in zip(old_lines, new_lines) if a != b]
        self.assertEqual(len(diff), 1)
        self.assertIn('"max_streams": 2', diff[0][0])
        self.assertIn('"max_streams": 4', diff[0][1])
        self.assertIn('"levels": [1, 2]', raw.decode("utf-8"))
        # 第二次运行是空操作，文件与 active 都字节不变
        before = self.overlay.read_bytes()
        proc2 = self.run_sync()
        self.assertEqual(proc2.returncode, 0, proc2.stderr)
        self.assertIn("already in sync", proc2.stdout)
        self.assertEqual(self.overlay.read_bytes(), before)
        self.assertEqual(self.active(), "X")

    def test_unmatched_fingerprint_fails_without_rewrite(self):
        self.conf.write_text("ctx_size=524288\nparallel_slots=8\n", encoding="utf-8")
        before = self.overlay.read_bytes()
        proc = self.run_sync()
        self.assertEqual(proc.returncode, 1)
        self.assertIn("no baseline overlay matches", proc.stderr)
        self.assertIn("available baselines: X", proc.stderr)
        self.assertEqual(self.overlay.read_bytes(), before)
        self.assertIsNone(self.active())

    def test_kv_unified_and_cache_ram_disambiguate_same_ctx_slots(self):
        """同 ctx_size/parallel_slots 的两份基线（H 非 unified / I 为 -kvu）必须靠 kv_unified+cache_ram 区分。"""
        # 把 X 变成"H 口径"：kv_unified=0、cache_ram=16384
        self.overlay.write_text(
            self.overlay_text.replace('"parallel_slots": 4\n',
                                      '"parallel_slots": 4,\n    "kv_unified": 0,\n    "cache_ram": 16384\n'),
            encoding="utf-8", newline="\n")
        # 再放一份 I 口径：同 ctx/slots，但 kv_unified=1、cache_ram=0
        # （unified 下单请求可吃满整池，max_context 必须写成 ctx_size 而非 ctx//slots）
        dup = self.bdir / "Y.json"
        dup.write_text(self.overlay.read_text(encoding="utf-8")
                       .replace('"baseline": "X"', '"baseline": "Y"')
                       .replace('"max_context": 131072', '"max_context": 524288')
                       .replace('"kv_unified": 0', '"kv_unified": 1')
                       .replace('"cache_ram": 16384', '"cache_ram": 0'),
                       encoding="utf-8", newline="\n")
        self.conf.write_text("ctx_size=524288\nparallel_slots=4\ncache_ram=16384\nkv_unified=0\n",
                             encoding="utf-8")
        proc = self.run_sync()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(self.active(), "X")

        self.conf.write_text("ctx_size=524288\nparallel_slots=4\ncache_ram=0\nkv_unified=1\n",
                             encoding="utf-8")
        proc = self.run_sync()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(self.active(), "Y")

        # 指纹里宣告的值与 conf 不符 -> 无匹配
        self.conf.write_text("ctx_size=524288\nparallel_slots=4\ncache_ram=1024\nkv_unified=1\n",
                             encoding="utf-8")
        proc = self.run_sync()
        self.assertEqual(proc.returncode, 1)
        self.assertIn("no baseline overlay matches", proc.stderr)

    def test_invalid_kv_unified_fails(self):
        self.conf.write_text("ctx_size=524288\nparallel_slots=4\nkv_unified=maybe\n", encoding="utf-8")
        before = self.overlay.read_bytes()
        proc = self.run_sync()
        self.assertEqual(proc.returncode, 1)
        self.assertIn("invalid kv_unified", proc.stderr)
        self.assertEqual(self.overlay.read_bytes(), before)
        self.assertIsNone(self.active())

    def test_ambiguous_fingerprint_fails(self):
        dup = self.bdir / "X2.json"
        dup.write_text(self.overlay_text.replace('"baseline": "X"', '"baseline": "X2"'),
                       encoding="utf-8", newline="\n")
        proc = self.run_sync()
        self.assertEqual(proc.returncode, 1)
        self.assertIn("ambiguous baseline overlay match", proc.stderr)
        self.assertIsNone(self.active())

    def test_max_context_mismatch_fails(self):
        self.overlay.write_text(self.overlay_text.replace('"max_context": 131072',
                                                          '"max_context": 262144'),
                                encoding="utf-8", newline="\n")
        before = self.overlay.read_bytes()
        proc = self.run_sync()
        self.assertEqual(proc.returncode, 1)
        self.assertIn("implies per-request ctx", proc.stderr)
        self.assertEqual(self.overlay.read_bytes(), before)

    def test_unified_max_context_equals_whole_pool(self):
        """kv_unified=1 时单请求可吃满整池：max_context 必须等于 ctx_size，而不是 ctx//slots。"""
        self.conf.write_text("ctx_size=524288\nparallel_slots=4\nkv_unified=1\ncache_ram=0\n",
                             encoding="utf-8")
        self.overlay.write_text(self.overlay_text.replace('"max_context": 131072',
                                                          '"max_context": 524288'),
                                encoding="utf-8", newline="\n")
        proc = self.run_sync()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        updated = json.loads(self.overlay.read_text(encoding="utf-8"))
        self.assertEqual(updated["limits"]["max_context"], 524288)
        # 反过来：unified 下仍写 ctx//slots（131072）应被判不一致
        self.overlay.write_text(self.overlay_text, encoding="utf-8", newline="\n")
        before = self.overlay.read_bytes()
        proc = self.run_sync()
        self.assertEqual(proc.returncode, 1)
        self.assertIn("implies per-request ctx = 524288", proc.stderr)
        self.assertEqual(self.overlay.read_bytes(), before)

    def test_parallel_slots_auto_warns_without_rewrite(self):
        self.conf.write_text("ctx_size=524288\nparallel_slots=auto\n", encoding="utf-8")
        before = self.overlay.read_bytes()
        proc = self.run_sync()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("auto", proc.stderr)
        self.assertEqual(self.overlay.read_bytes(), before)
        self.assertIsNone(self.active())

    def test_invalid_or_missing_conf_values_fail(self):
        for content in ("ctx_size=524288\nparallel_slots=0\n",
                        "ctx_size=524288\nparallel_slots=abc\n",
                        "ctx_size=1\n"):
            with self.subTest(content=content):
                self.conf.write_text(content, encoding="utf-8")
                before = self.overlay.read_bytes()
                proc = self.run_sync()
                self.assertEqual(proc.returncode, 1)
                self.assertIn("ERROR", proc.stderr)
                self.assertEqual(self.overlay.read_bytes(), before)

    def test_deploy_scripts_wire_sync_hook(self):
        scripts_dir = REPO_ROOT / "engine-llamaccp-avalon" / "scripts"
        lib = (scripts_dir / "lib.sh").read_text(encoding="utf-8")
        self.assertIn("sync_eval_config()", lib)
        self.assertIn("sync-eval-config.py", lib)
        self.assertIn("--baselines-dir", lib)
        self.assertIn("python3", lib)
        self.assertIn("python", lib)
        for name in ("05-install-service.sh", "start-once.sh"):
            text = (scripts_dir / name).read_text(encoding="utf-8")
            self.assertIn("sync_eval_config", text, name)
        restart = (scripts_dir / "restart-service.sh").read_text(encoding="utf-8")
        self.assertIn("start-once.sh", restart)

    def test_repo_baselines_match_active_conf(self):
        """仓库现状自证：当前 llm.conf 的指纹必须唯一命中一份 overlay，且 active 指向它。"""
        config_dir = REPO_ROOT / "engine-llamaccp-avalon" / "config"
        cfg = load_engine_config(config_dir / "eval.json")
        baseline = cfg["_provenance"]["baseline"]
        self.assertIsNotNone(baseline)
        self.assertEqual(baseline, active_baseline_name(config_dir))
        overlay = json.loads((config_dir / "baselines" / f"{baseline}.json").read_text(encoding="utf-8"))
        conf = (config_dir / "llm.conf").read_text(encoding="utf-8")
        values = dict(line.split("=", 1) for line in conf.splitlines()
                      if "=" in line and not line.strip().startswith("#"))
        ctx, slots = int(values["ctx_size"]), int(values["parallel_slots"])
        kv_unified = 1 if values.get("kv_unified", "0").strip() in ("1", "on", "true") else 0
        cache_ram = int(values["cache_ram"]) if values.get("cache_ram") else None
        fp = {"ctx_size": ctx, "parallel_slots": slots,
              "kv_unified": kv_unified, "cache_ram": cache_ram}
        self.assertEqual(overlay["llm_conf"]["ctx_size"], ctx)
        self.assertEqual(overlay["llm_conf"]["parallel_slots"], slots)
        self.assertEqual(overlay["limits"]["max_streams"], slots)
        # unified 下 n_ctx_seq = n_ctx → 单请求可吃满整池；非 unified 每槽 ctx//slots
        self.assertEqual(overlay["limits"]["max_context"], ctx if kv_unified == 1 else ctx // slots)
        # overlay 声明的指纹键必须与 llm.conf 一致（含 kv_unified / cache_ram）
        declared = {k: v for k, v in overlay["llm_conf"].items() if k != "file"}
        self.assertEqual(set(declared), {"ctx_size", "parallel_slots", "kv_unified", "cache_ram"})
        for key, value in declared.items():
            self.assertEqual(value, fp[key], key)
        # 指纹在仓库所有基线里唯一（overlay 声明了哪些键就比哪些键）
        hits = [p.stem for p in (config_dir / "baselines").glob("*.json")
                if all(fp.get(k) == v for k, v in
                       {kk: vv for kk, vv in json.loads(p.read_text(encoding="utf-8"))["llm_conf"].items()
                        if kk != "file"}.items())]
        self.assertEqual(hits, [baseline])


if __name__ == "__main__":
    unittest.main()
