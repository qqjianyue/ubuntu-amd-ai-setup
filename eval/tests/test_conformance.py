"""Offline tests for the conformance suite (interface-contract acceptance checks).

Run from the repo root:
    python -m unittest discover -s eval/tests -t . -p "test_*.py" -v
"""
from __future__ import annotations

import copy
import io
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.harness import schema_check  # noqa: E402
from eval.harness.adapters.conformance import CONFORMANCE_CHECKS  # noqa: E402
from eval.harness.cli import main as cli_main  # noqa: E402
from eval.harness.engine_config import load_engine_config, public_config  # noqa: E402
from eval.harness.result import validate_rows, validate_summary  # noqa: E402
from eval.harness.suites import conformance  # noqa: E402

ENGINES = ("engine-llamaccp-avalon", "engine-strata-rdna3", "engine-vllm-rocm")
PERF_FIELDS = (
    "client_wall_s", "ttft_s", "prefill_tok_s", "decode_tok_s", "decode_step_tok_s",
    "e2e_tok_s", "vram_peak_bytes", "vram_peak_gib", "draft_accept_rate",
)


def make_state(**overrides) -> dict:
    state = {
        "key": "test-key",
        "behaviors": {},
        "effort_status": {},
        "requests": [],
        "emit_tool_calls": True,
    }
    state.update(overrides)
    return state


def classify(body: dict) -> str:
    msgs = body.get("messages") or []
    content = msgs[-1].get("content") if msgs else None
    tools = body.get("tools") or []
    if body.get("reasoning_effort") is not None:
        return "reasoning_effort_compat"
    if body.get("stream"):
        return "reasoning_stream_order"
    if isinstance(content, list):
        types = {p.get("type") for p in content if isinstance(p, dict)}
        if "image_url" in types:
            return "multimodal_image"
        if "video_url" in types:
            return "multimodal_video"
        if "audio_url" in types or "file" in types:
            return "multimodal_unsupported"
    if tools and body.get("tool_choice") == "auto":
        sys_chars = sum(len(m.get("content", "")) for m in msgs if m.get("role") == "system")
        if sys_chars > 1000:
            return "tool_schema_large"
    if tools and isinstance(tools[0], dict) and tools[0].get("function", {}).get("name") == "get_weather":
        return "tool_call_parse"
    if isinstance(content, str) and content.startswith("Solve step by step:"):
        return "reasoning_content_split"
    return "large_payload_multiturn"


class FakeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, fmt, *args):  # noqa: A003 - silence test server logs
        pass

    @property
    def state(self) -> dict:
        return self.server.state

    def _send_json(self, status: int, obj: dict) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_sse(self, events: list[dict], done: bool = True) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for event in events:
            self.wfile.write(f"data: {json.dumps(event)}\n\n".encode("utf-8"))
            self.wfile.flush()
        if done:
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    def do_POST(self):  # noqa: N802
        path = self.path.split("?", 1)[0]
        st = self.state
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length) if length else b""
        try:
            body = json.loads(raw.decode("utf-8")) if raw else {}
        except ValueError:
            body = {}
        self._chat(path, body, len(raw))

    def _chat(self, path: str, body: dict, body_bytes: int) -> None:
        st = self.state
        if path != "/v1/chat/completions":
            self._send_json(404, {"error": "not found"})
            return
        if self.headers.get("Authorization") != "Bearer " + st["key"]:
            self._send_json(401, {"error": "Unauthorized"})
            return
        check = classify(body)
        behavior = st["behaviors"].get(check)
        st["requests"].append({"check": check, "body": body, "body_bytes": body_bytes})
        if behavior == "http_400" or (behavior == "http_400_on_64000" and body.get("max_tokens") == 64000):
            self._send_json(400, {"error": {"message": f"contract rejected: {check}"}})
            return

        if check == "reasoning_effort_compat":
            value = body.get("reasoning_effort")
            status = st["effort_status"].get(value, 400 if value in ("off", "ultra") else 200)
            if status == 200:
                self._send_json(200, {"choices": [{"message": {"content": "OK"}}]})
            else:
                self._send_json(status, {"error": {"message": f"unsupported reasoning_effort: {value}"}})
        elif check == "reasoning_stream_order":
            reasoning = {"choices": [{"delta": {"reasoning_content": "step 1"}, "finish_reason": None}]}
            content = {"choices": [{"delta": {"content": "80 km/h"}, "finish_reason": None}]}
            finish = {"choices": [{"delta": {}, "finish_reason": "stop"}]}
            if behavior == "late_reasoning":
                events = [content, reasoning, reasoning, finish]
            elif behavior == "no_stream_reasoning":
                events = [content, finish]
            else:
                events = [reasoning, reasoning, content, finish]
            self._send_sse(events)
        elif check == "reasoning_content_split":
            if behavior == "no_reasoning":
                msg = {"role": "assistant", "content": "80 km/h"}
            elif behavior == "leak_think":
                msg = {"role": "assistant", "reasoning_content": "step 1", "content": "<think>80 km/h"}
            else:
                msg = {"role": "assistant", "reasoning_content": "step 1: 120/1.5", "content": "80 km/h"}
            self._send_json(200, {"choices": [{"message": msg, "finish_reason": "stop"}]})
        elif check == "tool_schema_large":
            msg = {"role": "assistant", "content": "done"}
            if st["emit_tool_calls"]:
                msg["tool_calls"] = [{
                    "type": "function",
                    "function": {"name": "read", "arguments": '{"path": "README.md"}'},
                }]
            self._send_json(200, {"choices": [{"message": msg, "finish_reason": "stop"}]})
        elif check == "tool_call_parse":
            if behavior == "no_tool_calls":
                msg = {"role": "assistant", "content": "Sure, I will call get_weather."}
            elif behavior == "invalid_tool_calls":
                msg = {"role": "assistant", "tool_calls": [{
                    "function": {"name": "get_weather", "arguments": "not-json"}
                }]}
            else:
                msg = {"role": "assistant", "tool_calls": [{
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Beijing"}'},
                }]}
            self._send_json(200, {"choices": [{"message": msg, "finish_reason": "tool_calls"}]})
        elif check in ("multimodal_image", "multimodal_video"):
            token_key = "image_tokens" if check == "multimodal_image" else "video_tokens"
            self._send_json(200, {
                "choices": [{"message": {"content": "white"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "prompt_tokens_details": {token_key: 72}},
            })
        elif check == "multimodal_unsupported":
            if behavior == "unexpected_200":
                self._send_json(200, {"choices": [{"message": {"content": "ok"}}]})
            else:
                self._send_json(400, {"error": {"message": "Unsupported chat content part type"}})
        else:  # large_payload_multiturn
            self._send_json(200, {
                "choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 90000, "completion_tokens": 1},
            })


class FakeServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, state: dict):
        super().__init__(("127.0.0.1", 0), FakeHandler)
        self.state = state


class FakeServerContext:
    def __init__(self, state: dict):
        self.state = state
        self.server = FakeServer(state)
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


class ConformanceTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tmpdir = Path(self.tmp.name)
        self.key_file = self.tmpdir / "api-key"
        self.key_file.write_text("test-key\n", encoding="utf-8")

    def config_for(self, engine: str, base_url: str) -> dict:
        cfg = copy.deepcopy(load_engine_config(REPO_ROOT / engine / "config" / "eval.json"))
        cfg["endpoint"]["base_url"] = base_url
        cfg["endpoint"]["api_key_file"] = str(self.key_file)
        return cfg

    def write_config(self, cfg: dict) -> Path:
        path = self.tmpdir / "eval.json"
        path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def run_cli(self, cfg: dict, out_dir: Path, suite: str = "conformance") -> int:
        cfg_path = self.write_config(cfg)
        with mock.patch.object(sys, "argv", [
            "cli.py", "run-local", "--config", str(cfg_path), "--suite", suite,
            "--run-id", f"{cfg['engine']}/20261225-1200-conformance",
            "--tag", "conformance", "--out-dir", str(out_dir),
        ]):
            return cli_main()

    def read_result(self, out_dir: Path):
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        rows = [json.loads(line) for line in (out_dir / "requests.jsonl").read_text(encoding="utf-8").splitlines() if line]
        return summary, rows


class ConfigValidationTests(ConformanceTestBase):
    def test_repo_configs_validate_and_cover_check_catalog(self):
        schema = schema_check.load_schema("eval-config.schema.json")
        for engine in ENGINES:
            with self.subTest(engine=engine):
                cfg = load_engine_config(REPO_ROOT / engine / "config" / "eval.json")
                self.assertFalse(schema_check.validate(public_config(cfg), schema))
                node = cfg["suites"]["conformance"]
                self.assertTrue(node["enabled"])
                self.assertEqual(set(node["checks"]) | set(node["not_applicable"]), set(CONFORMANCE_CHECKS))
                parsed = conformance.parse_suite_config(cfg)
                self.assertEqual(parsed["checks"], node["checks"])

    def test_parse_suite_config_rejects_invalid_configs(self):
        base = load_engine_config(REPO_ROOT / "engine-vllm-rocm" / "config" / "eval.json")
        cases = [
            {"checks": []},
            {"checks": ["nonexistent_check"]},
            {"checks": ["tool_call_parse", "tool_call_parse"]},
            {"checks": ["multimodal_image"], "not_applicable": {"multimodal_image": "nope"}},
            {"checks": ["multimodal_image"], "not_applicable": {"nonexistent_check": "nope"}},
            {"checks": ["multimodal_image"], "not_applicable": {"tool_call_parse": ""}},
            {"checks": ["multimodal_video"]},
            {"checks": ["large_payload_multiturn"], "params": {"large_payload_rounds": 200}},
            {"checks": ["tool_call_parse"], "params": {"large_payload_max_tokens": []}},
            {"checks": ["tool_call_parse"], "params": {"tool_count": 0}},
        ]
        for overrides in cases:
            with self.subTest(overrides=overrides):
                cfg = copy.deepcopy(base)
                cfg["suites"]["conformance"] = {"enabled": True, **overrides}
                with self.assertRaises(ValueError):
                    conformance.parse_suite_config(cfg)

    def test_adapter_capability_mismatch_fails_before_requests(self):
        with FakeServerContext(make_state()) as srv:
            cfg = self.config_for("engine-strata-rdna3", srv.base_url)
            cfg["suites"]["conformance"]["not_applicable"].pop("tool_call_parse", None)
            cfg["suites"]["conformance"]["checks"] = ["tool_call_parse"]
            out_dir = self.tmpdir / "out_mismatch"
            with mock.patch.object(sys, "stderr", new=io.StringIO()) as err:
                code = self.run_cli(cfg, out_dir)
            self.assertEqual(code, 1)
            self.assertIn("does not support conformance check(s): tool_call_parse", err.getvalue())
            self.assertEqual(srv.state["requests"], [])
            self.assertFalse(out_dir.exists())

    def test_disabled_suite_rejected_by_cli(self):
        cfg = self.config_for("engine-vllm-rocm", "http://127.0.0.1:1")
        cfg["suites"]["conformance"] = {"enabled": False, "reason": "disabled for test"}
        with mock.patch.object(sys, "stderr", new=io.StringIO()) as err:
            code = self.run_cli(cfg, self.tmpdir / "out_disabled")
        self.assertEqual(code, 1)
        self.assertIn("disabled for test", err.getvalue())


class ConformanceRunTests(ConformanceTestBase):
    def test_vllm_all_checks_pass_and_results_validate(self):
        with FakeServerContext(make_state()) as srv:
            cfg = self.config_for("engine-vllm-rocm", srv.base_url)
            out_dir = self.tmpdir / "out_vllm"
            with mock.patch.object(sys, "stdout", new=io.StringIO()) as out:
                code = self.run_cli(cfg, out_dir)
            self.assertEqual(code, 0, out.getvalue())
            summary, rows = self.read_result(out_dir)
            validate_summary(summary)
            validate_rows(rows)
            self.assertEqual(summary["run"]["suite"], "conformance")
            self.assertEqual(summary["run"]["category"], "conformance")
            self.assertEqual(summary["protocol"]["warmup"], False)
            self.assertEqual(summary["protocol"]["metric_source"], {})
            self.assertEqual(summary["protocol"]["no_cache"],
                             {"method": "not_applicable_conformance", "verified": False})
            self.assertEqual(summary["cases"][0]["stats"], {})
            self.assertEqual(summary["cases"][0]["checks"]["passed"], len(cfg["suites"]["conformance"]["checks"]))
            self.assertTrue(summary["checks"]["passed"])
            self.assertIn("multimodal_video", summary["cases"][0]["params"]["not_applicable"])
            self.assertEqual([r["name"] for r in rows], cfg["suites"]["conformance"]["checks"])
            for row in rows:
                self.assertEqual(row["suite"], "conformance")
                self.assertEqual(row["case"], "conformance")
                self.assertTrue(row["checks"]["passed"])
                self.assertIsNone(row["checks"]["exact_input_pass"])
                self.assertIsNone(row["error"])
                self.assertIn("contract", row)
                for field in PERF_FIELDS:
                    self.assertNotIn(field, row)
            by_name = {r["name"]: r["contract"] for r in rows}
            self.assertEqual(by_name["tool_schema_large"]["tool_count"], 31)
            self.assertGreater(by_name["tool_schema_large"]["body_bytes"], 100000)
            self.assertEqual(by_name["tool_call_parse"]["tool_name"], "get_weather")
            self.assertEqual(by_name["reasoning_effort_compat"]["accepted"]["medium"], 200)
            self.assertEqual(by_name["reasoning_effort_compat"]["rejected"]["off"], 400)
            self.assertEqual(by_name["reasoning_stream_order"]["late_reasoning_chunks"], 0)
            self.assertEqual(by_name["multimodal_image"]["image_tokens"], 72)
            self.assertEqual(by_name["multimodal_unsupported"]["observed"],
                             {"audio": 400, "file": 400})
            self.assertEqual(by_name["large_payload_multiturn"]["status"],
                             {"64000": 200, "8192": 200})
            raw = (out_dir / "summary.json").read_text(encoding="utf-8") + (out_dir / "requests.jsonl").read_text(encoding="utf-8")
            self.assertNotIn("test-key", raw)
            self.assertIn("[PASS] tool_schema_large", out.getvalue())

    def test_failures_are_recorded_without_aborting(self):
        state = make_state(behaviors={
            "tool_schema_large": "http_400",
            "reasoning_content_split": "no_reasoning",
            "reasoning_stream_order": "late_reasoning",
            "multimodal_unsupported": "unexpected_200",
            "large_payload_multiturn": "http_400_on_64000",
        }, effort_status={"medium": 400})
        with FakeServerContext(state) as srv:
            cfg = self.config_for("engine-vllm-rocm", srv.base_url)
            out_dir = self.tmpdir / "out_fail"
            with mock.patch.object(sys, "stdout", new=io.StringIO()):
                code = self.run_cli(cfg, out_dir)
            self.assertEqual(code, 2)
            summary, rows = self.read_result(out_dir)
            validate_summary(summary)
            validate_rows(rows)
            expected_failed = {
                "tool_schema_large", "reasoning_effort_compat", "reasoning_content_split",
                "reasoning_stream_order", "multimodal_unsupported", "large_payload_multiturn",
            }
            self.assertEqual(set(summary["checks"]["failed"]), expected_failed)
            self.assertEqual(summary["cases"][0]["checks"]["total"], len(cfg["suites"]["conformance"]["checks"]))
            self.assertEqual(summary["cases"][0]["checks"]["passed"],
                             len(cfg["suites"]["conformance"]["checks"]) - len(expected_failed))
            by_name = {r["name"]: r for r in rows}
            self.assertEqual(by_name["tool_schema_large"]["contract"]["status"], 400)
            self.assertIn("reasoning_content", by_name["reasoning_content_split"]["error"])
            self.assertEqual(by_name["reasoning_stream_order"]["contract"]["late_reasoning_chunks"], 2)
            self.assertIn("audio", by_name["multimodal_unsupported"]["error"])
            self.assertEqual(by_name["large_payload_multiturn"]["contract"]["status"]["64000"], 400)
            self.assertTrue(by_name["tool_call_parse"]["checks"]["passed"])

    def test_tool_call_parse_and_leak_failures(self):
        with FakeServerContext(make_state(behaviors={
            "tool_call_parse": "no_tool_calls",
            "reasoning_content_split": "leak_think",
        })) as srv:
            cfg = self.config_for("engine-vllm-rocm", srv.base_url)
            cfg["suites"]["conformance"]["checks"] = ["tool_call_parse", "reasoning_content_split"]
            out_dir = self.tmpdir / "out_tool"
            with mock.patch.object(sys, "stdout", new=io.StringIO()):
                code = self.run_cli(cfg, out_dir)
            self.assertEqual(code, 2)
            summary, rows = self.read_result(out_dir)
            validate_summary(summary)
            validate_rows(rows)
            self.assertIn("no tool_calls emitted", rows[0]["error"])
            self.assertIn("think tags leaked", rows[1]["error"])
            self.assertTrue(rows[1]["contract"]["think_tags_leaked"])

    def test_multimodal_video_with_data_url(self):
        state = make_state()
        with FakeServerContext(state) as srv:
            cfg = self.config_for("engine-vllm-rocm", srv.base_url)
            cfg["suites"]["conformance"]["not_applicable"].pop("multimodal_video", None)
            cfg["suites"]["conformance"]["checks"] = ["multimodal_video"]
            cfg["suites"]["conformance"]["params"]["video_data_url"] = "data:video/mp4;base64,AAAA"
            out_dir = self.tmpdir / "out_video"
            with mock.patch.object(sys, "stdout", new=io.StringIO()):
                code = self.run_cli(cfg, out_dir)
            self.assertEqual(code, 0)
            summary, rows = self.read_result(out_dir)
            validate_summary(summary)
            validate_rows(rows)
            self.assertEqual(rows[0]["contract"]["video_tokens"], 72)
            self.assertEqual(state["requests"][0]["check"], "multimodal_video")

    def test_engine_specific_avalon_and_strata(self):
        expected = {
            "engine-llamaccp-avalon": ["large_payload_multiturn", "multimodal_image"],
            "engine-strata-rdna3": ["large_payload_multiturn"],
        }
        for engine, checks in expected.items():
            with self.subTest(engine=engine):
                with FakeServerContext(make_state()) as srv:
                    cfg = self.config_for(engine, srv.base_url)
                    out_dir = self.tmpdir / f"out_{engine}"
                    with mock.patch.object(sys, "stdout", new=io.StringIO()):
                        code = self.run_cli(cfg, out_dir)
                    self.assertEqual(code, 0)
                    summary, rows = self.read_result(out_dir)
                    validate_summary(summary)
                    validate_rows(rows)
                    self.assertEqual([r["name"] for r in rows], checks)
                    self.assertEqual(summary["cases"][0]["stats"], {})
                    self.assertEqual(summary["run"]["category"], "conformance")
                    self.assertTrue(summary["checks"]["passed"])
                    self.assertIn("tool_call_parse", summary["cases"][0]["params"]["not_applicable"])


if __name__ == "__main__":
    unittest.main()
