"""Offline tests for eval/harness smoke suite, adapters, schema validation and CLI exit codes.

Run from the repo root:
    python -m unittest discover -s eval/tests -t . -p "test_*.py" -v
"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.harness import schema_check  # noqa: E402
from eval.harness.adapters import (  # noqa: E402
    LlamacppAdapter,
    StrataAdapter,
    VllmAdapter,
    create_adapter,
)
from eval.harness.cli import main as cli_main  # noqa: E402
from eval.harness.engine_config import load_engine_config, public_config  # noqa: E402
from eval.harness.result import write_result  # noqa: E402
from eval.harness.suites import smoke  # noqa: E402

ENGINES = ("engine-llamaccp-avalon", "engine-strata-rdna3", "engine-vllm-rocm")
ADAPTER_BY_ENGINE = {
    "engine-llamaccp-avalon": LlamacppAdapter,
    "engine-strata-rdna3": StrataAdapter,
    "engine-vllm-rocm": VllmAdapter,
}


def load_repo_config(engine: str) -> dict:
    return load_engine_config(REPO_ROOT / engine / "config" / "eval.json")


def make_state(**overrides) -> dict:
    state = {
        "key": "test-key",
        "health_status": 200,
        "health_body": b"",
        "health_json": None,
        "models_requires_auth": True,
        "models_data": [{"id": "test-model", "object": "model"}],
        "chat_mode": "ok",
        "stream_mode": "ok",
        "props": {"n_ctx": 262144, "total_slots": 2},
        "completion": {"content": "Hello", "tokens_predicted": 8,
                       "timings": {"prompt_n": 3, "predicted_n": 8}},
        "version": "0.35.0",
        "metrics": "# HELP vllm_test x\n# TYPE vllm_test gauge\nvllm_test 1\n",
        "tokenize_status": 200,
        "requests": [],
    }
    state.update(overrides)
    return state


class FakeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, fmt, *args):  # noqa: A003 - silence test server logs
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

    def do_GET(self):  # noqa: N802
        path = self.path.split("?", 1)[0]
        st = self.state
        st["requests"].append({"method": "GET", "path": path})
        if path == "/health":
            if st["health_json"] is not None:
                self._send_json(st["health_status"], st["health_json"])
            else:
                body = st["health_body"]
                self.send_response(st["health_status"])
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
        elif path == "/health_generate":
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif path == "/version":
            self._send_json(200, {"version": st["version"]})
        elif path == "/metrics":
            body = st["metrics"].encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/props":
            if not self._authorized():
                self._send_json(401, {"error": "Unauthorized"})
                return
            self._send_json(200, st["props"])
        elif path == "/v1/models":
            if st["models_requires_auth"] and not self._authorized():
                self._send_json(401, {"error": "Unauthorized"})
                return
            self._send_json(200, {"object": "list", "data": st["models_data"]})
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
        st["requests"].append({"method": "POST", "path": path, "body": body})
        if path in ("/v1/chat/completions", "/completion", "/tokenize", "/detokenize") and not self._authorized():
            self._send_json(401, {"error": "Unauthorized"})
            return
        if path == "/v1/chat/completions":
            self._chat(body)
        elif path == "/completion":
            self._send_json(200, st["completion"])
        elif path == "/tokenize":
            if st["tokenize_status"] != 200:
                self._send_json(st["tokenize_status"], {"error": {"message": "tokenize failed"}})
            else:
                self._send_json(200, {"tokens": [1, 2, 3], "count": 3})
        elif path == "/detokenize":
            self._send_json(200, {"prompt": "Hello, evaluation harness."})
        else:
            self._send_json(404, {"error": {"message": "not found"}})

    def _chat(self, body: dict) -> None:
        st = self.state
        if body.get("stream"):
            mode = st["stream_mode"]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            events = [{"choices": [{"delta": {"role": "assistant"}, "finish_reason": None}]}]
            if mode != "empty":
                events.append({"choices": [{"delta": {"content": "hi"}, "finish_reason": None}]})
            if mode == "ok":
                events.append({"choices": [{"delta": {}, "finish_reason": "length"}],
                               "usage": {"completion_tokens": 2}})
            for event in events:
                self.wfile.write(f"data: {json.dumps(event)}\n\n".encode("utf-8"))
                self.wfile.flush()
            if mode == "ok":
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            return
        mode = st["chat_mode"]
        if mode == "error":
            self._send_json(500, {"error": {"message": "boom"}})
        elif mode == "empty":
            self._send_json(200, {
                "choices": [{"message": {"role": "assistant", "content": ""}, "finish_reason": "length"}],
                "usage": {"completion_tokens": 0},
            })
        else:
            self._send_json(200, {
                "choices": [{"message": {"role": "assistant", "content": "hi"}, "finish_reason": "length"}],
                "usage": {"completion_tokens": 2},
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


class SmokeTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tmpdir = Path(self.tmp.name)
        self.key_file = self.tmpdir / "api-key"
        self.key_file.write_text("test-key\n", encoding="utf-8")

    def config_for(self, engine: str, base_url: str, key_file_path: str | None = None,
                   checks: list[str] | None = None) -> dict:
        cfg = copy.deepcopy(load_repo_config(engine))
        cfg["endpoint"]["base_url"] = base_url
        cfg["endpoint"]["api_key_file"] = str(key_file_path if key_file_path is not None else self.key_file)
        if checks is not None:
            cfg["suites"]["smoke"]["checks"] = checks
        else:
            # deployment_probe reads local /proc (no service process on the offline test
            # machine); the generic fake-server cases exclude it. Dedicated coverage with an
            # injected fake tree lives in eval/tests/test_probe.py.
            cfg["suites"]["smoke"]["checks"] = [
                c for c in cfg["suites"]["smoke"]["checks"] if c != "deployment_probe"
            ]
        return cfg


class ConfigAndSchemaTests(unittest.TestCase):
    def test_engine_configs_validate(self):
        schema = schema_check.load_schema("eval-config.schema.json")
        for engine in ENGINES:
            with self.subTest(engine=engine):
                cfg = load_engine_config(REPO_ROOT / engine / "config" / "eval.json")
                # eval.json 只是基线无关的基座；只有叠加 baselines/<active>.json 后才是完整配置
                self.assertEqual(schema_check.validate(public_config(cfg), schema), [])
                self.assertEqual(cfg["engine"], engine)
                # SPEC §5.6: static engine metadata declared in eval.json
                self.assertTrue(cfg["engine_meta"].get("quant"), engine)
                self.assertTrue(cfg["engine_meta"].get("kv_dtype"), engine)
                if engine != "engine-strata-rdna3":  # Strata speculative is dynamic (active-profile)
                    self.assertTrue(cfg["engine_meta"].get("speculative"), engine)
                # every referenced smoke check is implemented by the adapter
                cls = ADAPTER_BY_ENGINE[engine]
                for name in cfg["suites"]["smoke"].get("checks", []):
                    self.assertTrue(hasattr(cls, "check_" + name), f"{engine}: missing check_{name}")

    def test_disabled_config_rejected_by_schema(self):
        schema = schema_check.load_schema("eval-config.schema.json")
        cfg = json.loads((REPO_ROOT / "engine-vllm-rocm" / "config" / "eval.json").read_text(encoding="utf-8"))
        cfg["suites"]["smoke"] = {"enabled": False}
        self.assertTrue(schema_check.validate(cfg, schema))

class SmokeSuiteTests(SmokeTestBase):
    def test_vllm_all_checks_pass_and_results_validate(self):
        with FakeServerContext(make_state()) as srv:
            cfg = self.config_for("engine-vllm-rocm", srv.base_url)
            run_id = "engine-vllm-rocm/20261224-0000-smoke"
            summary, rows = smoke.run_smoke(cfg, run_id, "smoke")
            out_dir = self.tmpdir / "out"
            write_result(out_dir, summary, rows)
            summary_text = (out_dir / "summary.json").read_text(encoding="utf-8")
            rows_text = (out_dir / "requests.jsonl").read_text(encoding="utf-8")
            # no secret material written into results or summary
            self.assertNotIn("test-key", summary_text)
            self.assertNotIn("test-key", rows_text)
            body = (srv.state["requests"] or [{}])
            self.assertTrue(body)
        self.assertTrue(summary["checks"]["passed"])
        self.assertEqual(summary["checks"]["failed"], [])
        expected_checks = cfg["suites"]["smoke"]["checks"]
        self.assertEqual(summary["cases"][0]["params"]["checks"], expected_checks)
        self.assertEqual(summary["cases"][0]["checks"]["total"], len(expected_checks))
        self.assertEqual(summary["cases"][0]["checks"]["passed"], len(expected_checks))
        self.assertEqual(summary["protocol"]["prompt_mode"], "none")
        self.assertFalse(summary["protocol"]["warmup"])
        self.assertEqual(len(rows), len(expected_checks))
        self.assertEqual([r["name"] for r in rows], expected_checks)
        by_name = {r["name"]: r for r in rows}
        self.assertIn("ttft_s", by_name["chat_stream"])
        self.assertIn("client_wall_s", by_name["chat_stream"])
        self.assertEqual(by_name["chat_stream"]["predicted_n"], 2)
        self.assertEqual(by_name["chat"]["predicted_n"], 2)
        # validate files against the published schemas
        summary_schema = schema_check.load_schema("summary.schema.json")
        request_schema = schema_check.load_schema("request.schema.json")
        written_summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(schema_check.validate(written_summary, summary_schema), [])
        lines = [json.loads(line) for line in (out_dir / "requests.jsonl").read_text(encoding="utf-8").splitlines()]
        for i, row in enumerate(lines):
            self.assertEqual(schema_check.validate(row, request_schema, path=f"$[{i}]"), [])

    def test_failures_are_recorded(self):
        state = make_state(
            health_status=503,
            health_json=None,
            health_body=b'{"error":{"message":"Loading model","code":503}}',
            models_data=[],
            chat_mode="empty",
            stream_mode="unterminated",
            tokenize_status=500,
        )
        with FakeServerContext(state) as srv:
            cfg = self.config_for(
                "engine-vllm-rocm", srv.base_url,
                checks=["health", "auth", "models", "chat", "chat_stream", "tokenize_roundtrip"],
            )
            summary, rows = smoke.run_smoke(cfg, "engine-vllm-rocm/20261224-0001-smoke", "smoke")
            write_result(self.tmpdir / "out", summary, rows)
        self.assertFalse(summary["checks"]["passed"])
        self.assertEqual(summary["checks"]["failed"],
                         ["health", "models", "chat", "chat_stream", "tokenize_roundtrip"])
        self.assertEqual(summary["cases"][0]["checks"], {"passed": 1, "total": 6})
        by_name = {r["name"]: r for r in rows}
        self.assertTrue(by_name["auth"]["checks"]["passed"])
        self.assertIn("Loading model", by_name["health"]["error"])
        self.assertIn("empty", by_name["models"]["error"])
        self.assertIn("HTTP 500", by_name["tokenize_roundtrip"]["error"])

    def test_missing_key_fails_protected_checks(self):
        with FakeServerContext(make_state()) as srv:
            cfg = self.config_for(
                "engine-vllm-rocm", srv.base_url,
                key_file_path=str(self.tmpdir / "missing-key"),
                checks=["health", "auth", "models", "chat", "chat_stream"],
            )
            summary, rows = smoke.run_smoke(cfg, "engine-vllm-rocm/20261224-0002-smoke", "smoke")
        by_name = {r["name"]: r for r in rows}
        self.assertTrue(summary["cases"][0]["checks"]["passed"] == 2)
        self.assertTrue(by_name["health"]["checks"]["passed"])
        self.assertTrue(by_name["auth"]["checks"]["passed"])
        for name in ("models", "chat", "chat_stream"):
            self.assertFalse(by_name[name]["checks"]["passed"])
            self.assertIn("api key unavailable", by_name[name]["error"])

    def test_chat_payload_engine_specific_fields(self):
        with FakeServerContext(make_state()) as srv:
            cfg = self.config_for("engine-vllm-rocm", srv.base_url, checks=["chat", "chat_stream"])
            smoke.run_smoke(cfg, "engine-vllm-rocm/20261224-0003-smoke", "smoke")
        chat_posts = [r for r in srv.state["requests"]
                      if r["method"] == "POST" and r["path"] == "/v1/chat/completions"]
        self.assertEqual(len(chat_posts), 2)
        for request in chat_posts:
            self.assertEqual(request["body"]["chat_template_kwargs"], {"enable_thinking": False})
            self.assertEqual(request["body"]["temperature"], 0)
            self.assertEqual(request["body"]["seed"], 42)
        self.assertNotIn("stream_options", chat_posts[0]["body"])
        self.assertEqual(chat_posts[1]["body"]["stream_options"], {"include_usage": True})


class AdapterTests(SmokeTestBase):
    def test_llamacpp_checks_pass(self):
        state = make_state(health_json={"status": "ok"})
        with FakeServerContext(state) as srv:
            cfg = self.config_for("engine-llamaccp-avalon", srv.base_url)
            summary, rows = smoke.run_smoke(cfg, "engine-llamaccp-avalon/20261224-0000-smoke", "smoke")
        self.assertTrue(summary["checks"]["passed"], summary["checks"]["failed"])
        by_name = {r["name"]: r for r in rows}
        self.assertEqual(by_name["completion"]["predicted_n"], 8)
        self.assertEqual(by_name["completion"]["prompt_n"], 3)
        self.assertTrue(by_name["props"]["checks"]["passed"])
        posts = [r for r in state["requests"] if r["path"] == "/completion"]
        self.assertEqual(posts[0]["body"]["prompt"], [108, 107, 109])
        self.assertFalse(posts[0]["body"]["cache_prompt"])

    def test_strata_health_requires_loaded(self):
        state = make_state(health_json={"status": "ok", "loaded": False, "service": "strata"})
        with FakeServerContext(state) as srv:
            cfg = self.config_for("engine-strata-rdna3", srv.base_url, checks=["health", "chat"])
            summary, rows = smoke.run_smoke(cfg, "engine-strata-rdna3/20261224-0000-smoke", "smoke")
            self.assertFalse(summary["checks"]["passed"])
            self.assertEqual(summary["checks"]["failed"], ["health"])
            self.assertIn("loaded", {r["name"]: r for r in rows}["health"]["error"])
            # now loaded=true -> health passes and chat body has the Strata fields
            state["health_json"] = {"status": "ok", "loaded": True, "service": "strata"}
            summary2, _ = smoke.run_smoke(cfg, "engine-strata-rdna3/20261224-0001-smoke", "smoke")
            chat_posts = [r for r in state["requests"]
                          if r["method"] == "POST" and r["path"] == "/v1/chat/completions"]
        self.assertTrue(summary2["checks"]["passed"])
        self.assertFalse(chat_posts[0]["body"]["cache_prompt"])
        self.assertEqual(chat_posts[0]["body"]["chat_template_kwargs"], {"enable_thinking": False})

    def test_auth_check_requires_401(self):
        state = make_state(models_requires_auth=False)
        with FakeServerContext(state) as srv:
            cfg = self.config_for("engine-vllm-rocm", srv.base_url, checks=["auth"])
            summary, rows = smoke.run_smoke(cfg, "engine-vllm-rocm/20261224-0004-smoke", "smoke")
        self.assertFalse(summary["checks"]["passed"])
        self.assertIn("HTTP 200", rows[0]["error"])

    def test_unsupported_check_fails(self):
        with FakeServerContext(make_state()) as srv:
            cfg = self.config_for("engine-vllm-rocm", srv.base_url, checks=["nonexistent_check"])
            summary, rows = smoke.run_smoke(cfg, "engine-vllm-rocm/20261224-0005-smoke", "smoke")
        self.assertFalse(summary["checks"]["passed"])
        self.assertIn("unsupported check", rows[0]["error"])
        self.assertEqual(rows[0]["trial"], 0)


class CliRunLocalTests(SmokeTestBase):
    def test_run_local_exit_codes(self):
        with FakeServerContext(make_state()) as srv:
            cfg = self.config_for("engine-vllm-rocm", srv.base_url, checks=["health", "auth"])
            cfg_path = self.tmpdir / "eval.json"
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            out_ok = self.tmpdir / "ok"
            code = cli_main([
                "run-local", "--config", str(cfg_path), "--suite", "smoke",
                "--run-id", "engine-vllm-rocm/20261224-0000-smoke", "--tag", "smoke",
                "--out-dir", str(out_ok),
            ])
            self.assertEqual(code, 0)
            self.assertTrue((out_ok / "summary.json").is_file())
            self.assertTrue((out_ok / "requests.jsonl").is_file())

            srv.state["health_status"] = 500
            out_bad = self.tmpdir / "bad"
            code = cli_main([
                "run-local", "--config", str(cfg_path), "--suite", "smoke",
                "--run-id", "engine-vllm-rocm/20261224-0001-smoke", "--tag", "smoke",
                "--out-dir", str(out_bad),
            ])
            self.assertEqual(code, 2)
            bad_summary = json.loads((out_bad / "summary.json").read_text(encoding="utf-8"))
            self.assertFalse(bad_summary["checks"]["passed"])

    def test_disabled_suite_rejected(self):
        cfg = copy.deepcopy(load_repo_config("engine-vllm-rocm"))
        cfg["suites"]["smoke"] = {"enabled": False, "reason": "test reason"}
        cfg_path = self.tmpdir / "eval.json"
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        code = cli_main([
            "run-local", "--config", str(cfg_path), "--suite", "smoke",
            "--run-id", "engine-vllm-rocm/20261224-0000-smoke", "--tag", "smoke",
            "--out-dir", str(self.tmpdir / "out"),
        ])
        self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main()
