"""Offline tests for the spec_stats suite and vLLM runtime/spec-counter probing.

Run from the repo root:
    python -m unittest discover -s eval/tests -t . -p "test_*.py" -v
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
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
from eval.harness.cli import main as cli_main  # noqa: E402
from eval.harness.engine_config import load_engine_config  # noqa: E402
from eval.harness.result import write_result  # noqa: E402
from eval.harness.suites import spec_stats  # noqa: E402

VERSION = "0.35.0+rocm101"


def make_state() -> dict:
    return {
        "key": "test-key",
        "lock": threading.Lock(),
        "requests": [],
        "version": VERSION,
        "emit_spec": True,
        "metric_style": "total",  # "total" -> *_total; "plain" -> no suffix
        "spec_visible_lazy": False,
        "spec_visible": True,
        "per_request": {
            "drafts": 3,
            "draft_tokens": 6,
            "accepted": 1,
            "pos_accepted": {0: 1, 1: 0},
            "prefill_s": 0.1,
            "decode_s": 0.2,
        },
        "cached_tokens": 0,
        "kv_override": None,
        "completion_override": None,
        "metrics": {
            "prefill_count": 0.0, "prefill_sum": 0.0,
            "decode_count": 0.0, "decode_sum": 0.0, "kv_sum": 0.0,
            "draft_steps": 0.0, "draft_tokens": 0.0, "accepted": 0.0,
            "pos0": 0.0, "pos1": 0.0,
        },
    }


def _record(state: dict, method: str, path: str, body=None) -> None:
    with state["lock"]:
        state["requests"].append({"method": method, "path": path, "body": body})


def _metric_name(state: dict, base: str) -> str:
    suffix = "_total" if state["metric_style"] == "total" else ""
    return f"vllm:{base}{suffix}"


def _metrics_text(state: dict) -> str:
    with state["lock"]:
        m = dict(state["metrics"])
        emit_spec = bool(state["emit_spec"] and state["spec_visible"])
        style = state["metric_style"]
    lines = [
        "# HELP vllm:request_prefill_time_seconds Histogram of prefill time.",
        "# TYPE vllm:request_prefill_time_seconds histogram",
        f'vllm:request_prefill_time_seconds_count{{engine="0",model_name="test"}} {m["prefill_count"]:.1f}',
        f'vllm:request_prefill_time_seconds_sum{{engine="0",model_name="test"}} {m["prefill_sum"]:.9f}',
        f'vllm:request_decode_time_seconds_count{{engine="0",model_name="test"}} {m["decode_count"]:.1f}',
        f'vllm:request_decode_time_seconds_sum{{engine="0",model_name="test"}} {m["decode_sum"]:.9f}',
        f'vllm:request_prefill_kv_computed_tokens_sum{{engine="0",model_name="test"}} {m["kv_sum"]:.1f}',
    ]
    if emit_spec:
        suffix = "_total" if style == "total" else ""
        lines.extend([
            f'vllm:spec_decode_num_drafts{suffix}{{engine="0",model_name="test"}} {m["draft_steps"]:.1f}',
            f'vllm:spec_decode_num_draft_tokens{suffix}{{engine="0",model_name="test"}} {m["draft_tokens"]:.1f}',
            f'vllm:spec_decode_num_accepted_tokens{suffix}{{engine="0",model_name="test"}} {m["accepted"]:.1f}',
            f'vllm:spec_decode_num_accepted_tokens_per_pos{suffix}{{engine="0",model_name="test",position="0"}} {m["pos0"]:.1f}',
            f'vllm:spec_decode_num_accepted_tokens_per_pos{suffix}{{engine="0",model_name="test",position="1"}} {m["pos1"]:.1f}',
        ])
    return "\n".join(lines) + "\n"


class SpecStatsFakeHandler(BaseHTTPRequestHandler):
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
        if path == "/version":
            self._send_json(200, {"version": st["version"]})
        elif path == "/metrics":
            body = _metrics_text(st).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self._send_json(404, {"error": {"message": "not found"}})

    def _add_metrics(self, state: dict, *, prefill_s: float, decode_s: float, kv_tokens: int,
                     spec: dict | None = None) -> None:
        with state["lock"]:
            m = state["metrics"]
            m["prefill_count"] += 1.0
            m["prefill_sum"] += prefill_s
            m["decode_count"] += 1.0
            m["decode_sum"] += decode_s
            m["kv_sum"] += kv_tokens
            if spec is not None:
                m["draft_steps"] += spec["drafts"]
                m["draft_tokens"] += spec["draft_tokens"]
                m["accepted"] += spec["accepted"]
                m["pos0"] += spec["pos_accepted"].get(0, 0)
                m["pos1"] += spec["pos_accepted"].get(1, 0)
            if state["spec_visible_lazy"]:
                state["spec_visible"] = True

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
        if path != "/v1/completions":
            self._send_json(404, {"error": {"message": "not found"}})
            return
        if not self._authorized():
            self._send_json(401, {"error": "Unauthorized"})
            return
        prompt = body.get("prompt")
        if isinstance(prompt, list):
            pn = len(prompt)
        else:
            pn = 64
        npredict = int(body.get("max_tokens") or 0)
        cfg = st["per_request"]
        if body.get("stream") is not True:
            # warmup (not scored)
            self._add_metrics(
                st, prefill_s=0.05, decode_s=0.1, kv_tokens=pn,
                spec={"drafts": 1, "draft_tokens": 2, "accepted": 1,
                      "pos_accepted": {0: 1, 1: 0}},
            )
            self._send_json(200, {
                "choices": [{"text": "warm", "finish_reason": "length"}],
                "usage": {"prompt_tokens": pn, "completion_tokens": 16},
            })
            return
        comp = st["completion_override"] if st["completion_override"] is not None else npredict
        kv_tokens = st["kv_override"] if st["kv_override"] is not None else pn
        self._add_metrics(
            st, prefill_s=cfg["prefill_s"], decode_s=cfg["decode_s"], kv_tokens=kv_tokens,
            spec={
                "drafts": cfg["drafts"], "draft_tokens": cfg["draft_tokens"],
                "accepted": cfg["accepted"], "pos_accepted": cfg["pos_accepted"],
            },
        )
        self._start_sse()
        self._sse({"id": "cmpl-1", "object": "text_completion",
                   "choices": [{"index": 0, "text": "Hello", "finish_reason": None}]})
        self._sse({"id": "cmpl-1", "object": "text_completion",
                   "choices": [{"index": 0, "text": "", "finish_reason": "length"}]})
        usage = {
            "prompt_tokens": pn,
            "completion_tokens": comp,
            "total_tokens": pn + comp,
            "prompt_tokens_details": {"cached_tokens": st["cached_tokens"]},
        }
        self._sse({"id": "cmpl-1", "object": "text_completion", "choices": [], "usage": usage})
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class SpecStatsFakeServerContext:
    def __init__(self, state: dict):
        self.state = state
        self.server = None

    def __enter__(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), SpecStatsFakeHandler)
        self.server.state = self.state
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
        return False


class SpecStatsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tmpdir = Path(self.tmp.name)
        self.key_file = self.tmpdir / "api-key"
        self.key_file.write_text("test-key\n", encoding="utf-8")

    def config_for(self, base_url: str, *, prompts_count: int = 2, npredict: int = 4,
                   repeats: int = 2, source: str = "metrics", warmup: bool = True) -> dict:
        cfg = copy.deepcopy(load_engine_config(REPO_ROOT / "engine-vllm-rocm" / "config" / "eval.json"))
        cfg["endpoint"]["base_url"] = base_url
        cfg["endpoint"]["api_key_file"] = str(self.key_file)
        cfg["warmup"] = warmup
        cfg["suites"]["spec_stats"] = {
            "enabled": True,
            "source": source,
            "prompts": prompts_count,
            "npredict": npredict,
            "repeats": repeats,
        }
        return cfg

    def run_and_validate(self, cfg: dict, tag: str = "spec_stats"):
        run_id = f"engine-vllm-rocm/20261225-0000-{tag}"
        summary, rows = spec_stats.run_spec_stats(cfg, run_id, tag)
        out_dir = self.tmpdir / f"out-{time.monotonic_ns()}"
        write_result(out_dir, summary, rows)
        summary_text = (out_dir / "summary.json").read_text(encoding="utf-8")
        rows_text = (out_dir / "requests.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("test-key", summary_text)
        self.assertNotIn("test-key", rows_text)
        written = json.loads(summary_text)
        self.assertEqual(schema_check.validate(written, schema_check.load_schema("summary.schema.json")), [])
        lines = [json.loads(line) for line in rows_text.splitlines()]
        self.assertEqual(len(lines), len(rows))
        req_schema = schema_check.load_schema("request.schema.json")
        for i, row in enumerate(lines):
            self.assertEqual(schema_check.validate(row, req_schema, path=f"$[{i}]"), [])
        return summary, rows

    def test_spec_stats_rounds_metrics_and_runtime_metadata(self):
        state = make_state()
        with SpecStatsFakeServerContext(state) as srv:
            cfg = self.config_for(srv.base_url, prompts_count=2, npredict=4, repeats=2)
            summary, rows = self.run_and_validate(cfg)
        self.assertTrue(summary["checks"]["passed"], summary["checks"]["failed"])
        self.assertEqual(summary["checks"]["failed"], [])
        engine = summary["run"]["engine"]
        self.assertEqual(engine["runtime"]["engine_version"], VERSION)
        spec = engine["runtime"]["spec_decode"]
        self.assertTrue(spec["available"])
        self.assertEqual(spec["source"], "metrics")
        self.assertIsNone(spec["reason"])
        self.assertEqual(spec["metrics"], {
            "drafts": "vllm:spec_decode_num_drafts_total",
            "draft_tokens": "vllm:spec_decode_num_draft_tokens_total",
            "accepted": "vllm:spec_decode_num_accepted_tokens_total",
            "accepted_per_pos": "vllm:spec_decode_num_accepted_tokens_per_pos_total",
        })
        self.assertEqual(summary["protocol"]["prompt_mode"], "none")
        self.assertTrue(summary["protocol"]["no_cache"]["verified"])
        self.assertEqual(summary["protocol"]["metric_source"]["draft_accept_rate"], "metrics")
        case = summary["cases"][0]
        self.assertEqual(case["case"], "spec")
        self.assertEqual(case["checks"], {"passed": 2, "total": 2})
        self.assertEqual(case["params"]["prompts"], 2)
        self.assertEqual(case["params"]["npredict"], 4)
        self.assertEqual(case["params"]["repeats"], 2)
        stats = case["stats"]
        self.assertEqual(stats["draft_accept_rate"]["median"], 0.1667)  # (2*1) / (2*6)
        self.assertEqual(stats["mean_accept_len"]["median"], 1.333)     # 1 + 2/6
        self.assertEqual(stats["draft_steps"]["median"], 6.0)           # 2 prompts x 3
        self.assertEqual(stats["draft_n"]["median"], 12.0)              # 2 prompts x 6
        self.assertEqual(stats["draft_n_accepted"]["median"], 2.0)
        self.assertEqual(stats["e2e_tok_s"]["n"], 2)
        self.assertEqual([row["name"] for row in rows], ["spec-r0", "spec-r1"])
        for row in rows:
            self.assertEqual(row["prompt_n"], 128)        # 2 prompts x 64
            self.assertEqual(row["predicted_n"], 8)       # 2 prompts x 4
            self.assertEqual(row["cache_n"], 0)
            self.assertTrue(row["no_cache_verified"])
            self.assertEqual(row["draft_steps"], 6)
            self.assertEqual(row["draft_n"], 12)
            self.assertEqual(row["draft_n_accepted"], 2)
            self.assertEqual(row["draft_accept_rate"], 0.1667)
            self.assertEqual(row["mean_accept_len"], 1.333)
            self.assertEqual(row["draft_pos_accept"], [0.3333, 0.0])
            self.assertEqual(row["true_decode_steps"], 6)  # 8 - 2
            self.assertTrue(row["checks"]["passed"])
        scored = [r for r in state["requests"]
                  if r["method"] == "POST" and r["body"].get("stream") is True]
        self.assertEqual(len(scored), 4)
        salts = [r["body"]["cache_salt"] for r in scored]
        self.assertEqual(len(set(salts)), 4)
        self.assertEqual([r["body"]["prompt"] for r in scored[:2]], list(prompts.SPEC_PROMPTS[:2]))
        self.assertEqual([r["body"]["max_tokens"] for r in scored], [4, 4, 4, 4])

    def test_spec_stats_accepts_metric_aliases_without_total_suffix(self):
        state = make_state()
        state["metric_style"] = "plain"
        with SpecStatsFakeServerContext(state) as srv:
            cfg = self.config_for(srv.base_url, prompts_count=1, npredict=4,
                                  repeats=1, warmup=False)
            summary, rows = self.run_and_validate(cfg)
        self.assertTrue(summary["checks"]["passed"], summary["checks"]["failed"])
        spec = summary["run"]["engine"]["runtime"]["spec_decode"]
        self.assertTrue(spec["available"])
        self.assertEqual(spec["metrics"]["drafts"], "vllm:spec_decode_num_drafts")
        self.assertEqual(spec["metrics"]["accepted"], "vllm:spec_decode_num_accepted_tokens")
        self.assertEqual(rows[0]["draft_accept_rate"], 0.1667)

    def test_spec_stats_collects_resource_peak_fields(self):
        card_dir = self.tmpdir / "card0" / "device"
        card_dir.mkdir(parents=True)
        (card_dir / "mem_info_vram_used").write_text(str(3 * 2 ** 30), encoding="ascii")
        (card_dir / "mem_info_vram_total").write_text(str(8 * 2 ** 30), encoding="ascii")
        meminfo = self.tmpdir / "meminfo"
        meminfo.write_text("MemTotal: 100 kB\nMemAvailable: 1048576 kB\n", encoding="ascii")
        state = make_state()
        with mock.patch.object(sampler_module, "VRAM_GLOB",
                               str(card_dir / "mem_info_vram_used")), \
                mock.patch.object(sampler_module, "MEMINFO_PATH", str(meminfo)), \
                SpecStatsFakeServerContext(state) as srv:
            cfg = self.config_for(srv.base_url, prompts_count=1, npredict=4,
                                  repeats=2, warmup=False)
            summary, rows = self.run_and_validate(cfg, tag="resource")
        self.assertTrue(summary["checks"]["passed"], summary["checks"]["failed"])
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(row["vram_before_bytes"], 3 * 2 ** 30)
            self.assertEqual(row["vram_peak_bytes"], 3 * 2 ** 30)
            self.assertEqual(row["vram_total_bytes"], 8 * 2 ** 30)
            self.assertEqual(row["vram_cards"], {
                "card0": {
                    "before_bytes": 3 * 2 ** 30,
                    "peak_bytes": 3 * 2 ** 30,
                    "total_bytes": 8 * 2 ** 30,
                }
            })
            self.assertEqual(row["mem_available_before_bytes"], 2 ** 30)
            self.assertEqual(row["mem_available_min_bytes"], 2 ** 30)
        stats = summary["cases"][0]["stats"]
        self.assertEqual(stats["vram_peak_gib"],
                         {"median": 3.0, "min": 3.0, "max": 3.0, "mean": 3.0, "n": 2})
        self.assertEqual(stats["vram_total_gib"]["median"], 8.0)
        self.assertEqual(stats["mem_avail_min_gib"],
                         {"median": 1.0, "min": 1.0, "max": 1.0, "mean": 1.0, "n": 2})
        self.assertEqual(stats["vram_before_gib"]["median"], 3.0)
        self.assertEqual(stats["vram_peak_delta_gib"]["median"], 0.0)
        self.assertEqual(stats["mem_avail_before_gib"]["median"], 1.0)
        self.assertEqual(stats["mem_avail_drop_gib"]["median"], 0.0)

    def test_spec_stats_lazy_counter_registration_succeeds_after_probe_warmup(self):
        state = make_state()
        state["spec_visible"] = False
        state["spec_visible_lazy"] = True
        with SpecStatsFakeServerContext(state) as srv:
            cfg = self.config_for(srv.base_url, prompts_count=1, npredict=4,
                                  repeats=1, warmup=True)
            summary, rows = self.run_and_validate(cfg)
        self.assertTrue(summary["checks"]["passed"], summary["checks"]["failed"])
        self.assertTrue(summary["run"]["engine"]["runtime"]["spec_decode"]["available"])
        self.assertEqual(rows[0]["draft_accept_rate"], 0.1667)

    def test_spec_stats_missing_counters_fail_preflight_with_explicit_reason(self):
        state = make_state()
        state["emit_spec"] = False
        with SpecStatsFakeServerContext(state) as srv:
            cfg = self.config_for(srv.base_url, prompts_count=1, npredict=4, repeats=1)
            with self.assertRaises(RuntimeError) as ctx:
                spec_stats.run_spec_stats(cfg, "engine-vllm-rocm/20261225-0000-spec", "spec")
        message = str(ctx.exception)
        self.assertIn("spec_stats unavailable", message)
        self.assertIn("missing spec_decode counters", message)
        self.assertIn("spec_decode_num_drafts_total", message)
        self.assertIn(VERSION, message)
        scored = [r for r in state["requests"]
                  if r["method"] == "POST" and r["body"].get("stream") is True]
        self.assertEqual(scored, [])

    def test_spec_stats_invariant_mismatch_fails_round(self):
        state = make_state()
        state["per_request"]["drafts"] = 10
        state["per_request"]["draft_tokens"] = 20
        state["per_request"]["accepted"] = 1
        with SpecStatsFakeServerContext(state) as srv:
            cfg = self.config_for(srv.base_url, prompts_count=1, npredict=4, repeats=1)
            summary, rows = self.run_and_validate(cfg, tag="invariant")
        self.assertFalse(summary["checks"]["passed"])
        self.assertEqual(summary["checks"]["failed"], ["spec/r0"])
        self.assertIn("spec_decode invariant mismatch", rows[0]["error"])
        self.assertFalse(rows[0]["checks"]["passed"])
        self.assertEqual(summary["cases"][0]["stats"], {})

    def test_spec_stats_capability_and_config_validation(self):
        avalon_cfg = copy.deepcopy(
            load_engine_config(REPO_ROOT / "engine-llamaccp-avalon" / "config" / "eval.json")
        )
        avalon_cfg["endpoint"]["base_url"] = "http://127.0.0.1:9"
        avalon_cfg["endpoint"]["api_key_file"] = str(self.key_file)
        avalon_cfg["suites"]["spec_stats"] = {
            "enabled": True, "source": "timings", "prompts": 3, "npredict": 4, "repeats": 1,
        }
        with self.assertRaises(ValueError) as ctx:
            spec_stats.run_spec_stats(avalon_cfg, "engine-llamaccp-avalon/20261225-0000-spec", "spec")
        self.assertIn("does not support spec_stats", str(ctx.exception))

        bad_cfg = self.config_for("http://127.0.0.1:9", prompts_count=4)
        with self.assertRaises(ValueError) as ctx:
            spec_stats.run_spec_stats(bad_cfg, "engine-vllm-rocm/20261225-0000-spec", "spec")
        self.assertIn("prompts must be <=", str(ctx.exception))

    def test_cli_run_local_dispatches_spec_stats(self):
        state = make_state()
        with SpecStatsFakeServerContext(state) as srv:
            cfg = self.config_for(srv.base_url, prompts_count=1, npredict=4,
                                  repeats=1, warmup=False)
            cfg_path = self.tmpdir / "eval.json"
            cfg_path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
            out_dir = self.tmpdir / "spec-result"
            stdout = io.StringIO()
            stderr = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = cli_main([
                    "run-local", "--config", str(cfg_path), "--suite", "spec_stats",
                    "--run-id", "engine-vllm-rocm/20261225-0000-spec",
                    "--tag", "spec", "--out-dir", str(out_dir),
                ])
        self.assertEqual(code, 0, stderr.getvalue())
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["run"]["suite"], "spec_stats")
        self.assertTrue(summary["checks"]["passed"])
        self.assertIn("[PASS] spec-r0", stdout.getvalue())

    def test_parse_prometheus_labelled_and_positions(self):
        text = "\n".join([
            'vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="0"} 10',
            'vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="0"} 2',
            'vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="1"} 3',
            'vllm:spec_decode_num_accepted_tokens_total{engine="0"} 5',
        ])
        labelled = metrics.parse_prometheus_labelled(text)
        positions = metrics.prometheus_positions(
            labelled, "vllm:spec_decode_num_accepted_tokens_per_pos_total"
        )
        self.assertEqual(positions, {0: 12.0, 1: 3.0})
        flat = metrics.parse_prometheus(text)
        self.assertEqual(flat["vllm:spec_decode_num_accepted_tokens_per_pos_total"], 15.0)
        self.assertEqual(flat["vllm:spec_decode_num_accepted_tokens_total"], 5.0)


if __name__ == "__main__":
    unittest.main()
