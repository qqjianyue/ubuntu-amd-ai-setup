"""Offline tests for split local-eval / remote-collect execution.

No real SSH, sockets or target host is touched: the remote collector and SSH
transport are replaced by in-memory fakes.
"""
from __future__ import annotations

import io
import json
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from eval.harness import apikey, remote_exec, runtime
from eval.harness.cli import resolve_client_base_url
from eval.harness.engine_config import load_engine_config
from eval.harness.sampler import ResourceSampler

REPO_ROOT = Path(__file__).resolve().parents[2]


class FakeFeed:
    """Deterministic sample feed with window()/request_sample()."""

    def __init__(self, rows):
        self.rows = list(rows)

    def request_sample(self, timeout=5.0):
        return dict(self.rows[0]) if self.rows else None

    def window(self, start_ts, end_ts):
        return [dict(r) for r in self.rows]


class RuntimeContextTests(unittest.TestCase):
    def tearDown(self):
        runtime.reset()

    def test_default_and_reset(self):
        self.assertEqual(runtime.get().mode, "direct")
        self.assertIsNone(runtime.get().api_key)
        self.assertEqual(runtime.hostname(), socket.gethostname())
        runtime.configure(mode="local", target_host="u3950x", api_key="secret-in-memory")
        self.assertEqual(runtime.hostname(), "u3950x")
        self.assertEqual(apikey.load_api_key(None), ("secret-in-memory", None))
        runtime.reset()
        self.assertIsNone(runtime.get().api_key)
        self.assertEqual(runtime.get().mode, "direct")

    def test_unknown_field_rejected(self):
        with self.assertRaises(ValueError):
            runtime.configure(not_a_field=1)

    def test_resolve_client_base_url_explicit_and_derived(self):
        cfg = load_engine_config(REPO_ROOT / "engine-vllm-rocm" / "config" / "eval.json")
        url, err = resolve_client_base_url(cfg)
        self.assertIsNone(err)
        self.assertEqual(url, "http://192.168.31.160:8082")
        cfg = dict(cfg, endpoint=dict(cfg["endpoint"]))
        cfg["endpoint"].pop("client_base_url")
        url, err = resolve_client_base_url(cfg)
        self.assertIsNone(err)
        self.assertEqual(url, "http://192.168.31.160:8082")


class RemoteSampleFeedTests(unittest.TestCase):
    def test_feed_streams_samples_and_windows(self):
        rows = [
            {"vram_used": 100, "vram_total": 1000, "mem_available": 500,
             "vram_cards": {"card0": {"used": 100, "total": 1000}}},
            {"vram_used": 300, "vram_total": 1000, "mem_available": 400,
             "vram_cards": {"card0": {"used": 300, "total": 1000}}},
        ]

        def fake_proc_factory():
            import os
            r_fd, w_fd = os.pipe()
            proc = mock.Mock()
            proc.stdin = io.BytesIO()
            proc.stdout = os.fdopen(r_fd, "rb")
            proc.stderr = io.BytesIO(b"")
            proc.wait.return_value = 0
            payload = b"".join(
                (json.dumps(r, separators=(",", ":")) + "\n").encode("utf-8") for r in rows
            )
            threading.Thread(target=lambda: (os.write(w_fd, payload), os.close(w_fd)),
                             daemon=True).start()
            return proc

        feed = remote_exec.RemoteSampleFeed("fake-target", interval_s=0.01,
                                            proc_factory=fake_proc_factory)
        feed.start()
        time.sleep(0.05)
        latest = feed.request_sample()
        self.assertIn(latest["vram_used"], (100, 300))
        t0 = time.time()
        window = feed.window(t0 - 10, t0 + 10)
        self.assertEqual(len(window), 2)
        feed.stop()

    def test_injected_sampler_module_is_standalone(self):
        """sampler.py must remain importable when injected as a standalone script."""
        source = (Path(remote_exec.__file__).parent / "sampler.py").read_text(encoding="utf-8")
        proc = subprocess.run([sys.executable, "-c", source + "\nResourceSampler()\n"],
                              capture_output=True, timeout=15)
        self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", "replace"))


class SamplerFeedIntegrationTests(unittest.TestCase):
    def tearDown(self):
        runtime.reset()

    def test_sampler_uses_feed_from_runtime(self):
        rows = [
            {"vram_used": 100, "vram_total": 1000, "mem_available": 500,
             "vram_cards": {"card0": {"used": 100, "total": 1000}}},
            {"vram_used": 300, "vram_total": 1000, "mem_available": 400,
             "vram_cards": {"card0": {"used": 300, "total": 1000}}},
        ]
        runtime.configure(mode="local", sample_feed=FakeFeed(rows))
        sampler = ResourceSampler()
        self.assertIs(sampler.feed, runtime.get().sample_feed)
        sampler.start()
        sampler.stop()
        self.assertEqual(sampler.vram_before_bytes(), 100)
        self.assertEqual(sampler.vram_peak_bytes(), 300)
        self.assertEqual(sampler.vram_total_bytes(), 1000)
        self.assertEqual(sampler.mem_available_before_bytes(), 500)
        self.assertEqual(sampler.mem_available_min_bytes(), 400)
        self.assertEqual(sampler.vram_cards_summary(), {
            "card0": {"before_bytes": 100, "peak_bytes": 300, "total_bytes": 1000},
        })


class ProbeCollectorTests(unittest.TestCase):
    def tearDown(self):
        runtime.reset()

    def test_check_deployment_probe_uses_remote_collector(self):
        from eval.harness.adapters.base import BaseAdapter
        from eval.harness.engine_config import load_engine_config
        cfg = load_engine_config(REPO_ROOT / "engine-llamaccp-avalon" / "config" / "eval.json")
        calls = []

        def collector(pattern):
            calls.append(pattern)
            return {
                "pattern": pattern, "found_pids": [11], "pid": 11, "cmdline": ["llama-server"],
                "vram_cards": {"card0": {"used_bytes": 100, "total_bytes": 1000, "gtt_used_bytes": None}},
                "process_vram": None, "meminfo": {"mem_available_bytes": 500},
                "process_status": None, "smaps_rollup": None, "smaps_top": [], "errors": [],
            }

        runtime.configure(mode="local", probe_collector=collector)
        outcome = BaseAdapter(cfg, None).check_deployment_probe()
        self.assertTrue(outcome.passed, outcome.error)
        self.assertEqual(calls, ["Avalon/build/bin/llama-server"])
        self.assertEqual(outcome.fields["probe"]["pid"], 11)


class PreflightTests(unittest.TestCase):
    def tearDown(self):
        runtime.reset()

    def test_preflight_reports_missing_env_with_hints(self):
        from eval.harness.cli import preflight_local_env
        cfg = load_engine_config(REPO_ROOT / "engine-llamaccp-avalon" / "config" / "eval.json")
        with mock.patch("eval.harness.cli.remote_exec.remote_hostname", side_effect=RuntimeError("no ssh")), \
             mock.patch("eval.harness.cli.shutil.which", return_value=None), \
             mock.patch("eval.harness.cli.socket.create_connection", side_effect=OSError("refused")):
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                pre = preflight_local_env(cfg, "ubuntu", "smoke",
                                          "http://192.168.31.160:8080", need_resource_sample=False)
        self.assertFalse(pre["ok"])
        self.assertTrue(any("OpenSSH" in h for h in pre["hints"]))
        self.assertTrue(any("防火墙" in h for h in pre["hints"]))


class CliAlwaysLocalTests(unittest.TestCase):
    """The CLI must have no remote-upload fallback: local env must be prepared instead."""

    def test_no_remote_mode_flag(self):
        from eval.harness import cli
        for extra in (["--mode", "remote"], ["--keep-remote"], ["--timeout", "10"]):
            with self.subTest(extra=extra):
                argv = ["cli.py", "run", "--engine", "engine-llamaccp-avalon", *extra]
                with mock.patch.object(sys, "argv", argv), \
                     mock.patch.object(sys, "stderr", io.StringIO()), \
                     mock.patch.object(sys, "stdout", io.StringIO()):
                    with self.assertRaises(SystemExit) as ctx:
                        cli.main()
                self.assertEqual(ctx.exception.code, 2)

    def test_no_upload_helpers_left(self):
        from eval.harness import cli
        self.assertFalse(hasattr(cli, "build_upload_tar"))
        self.assertFalse(hasattr(cli, "_ssh_try_cat"))

    def test_run_always_dispatches_local_split(self):
        from eval.harness import cli
        tag = f"no-remote-{time.time_ns()}"
        argv = ["cli.py", "run", "--engine", "engine-llamaccp-avalon",
                "--suite", "smoke", "--tag", tag]
        with mock.patch.object(sys, "argv", argv), \
             mock.patch.object(cli, "cmd_run_local_mode", return_value=0) as dispatch, \
             mock.patch.object(sys, "stdout", io.StringIO()):
            rc = cli.main()
        self.assertEqual(rc, 0)
        self.assertEqual(dispatch.call_count, 1)
        self.assertEqual(dispatch.call_args.args[3], "smoke")

    def test_repo_configs_have_no_remote_python(self):
        for engine in ("engine-llamaccp-avalon", "engine-strata-rdna3", "engine-vllm-rocm"):
            with self.subTest(engine=engine):
                cfg = load_engine_config(REPO_ROOT / engine / "config" / "eval.json")
                self.assertNotIn("python", cfg["remote"])


if __name__ == "__main__":
    unittest.main()
