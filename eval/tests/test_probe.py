"""Offline tests for the deployment probe (eval/harness/probe.py) and its smoke
``deployment_probe`` check wiring (SPEC §6.1).

The probe reads /proc and /sys; every test injects a fake tree via the ``root``
parameter, so no real service or host state is needed. The fd-based process VRAM
test needs os.symlink (unprivileged on Windows without Developer Mode) and is
skipped when unavailable; the fdinfo parser itself is tested without symlinks.

Run from the repo root:
    python -m unittest discover -s eval/tests -t . -p "test_*.py" -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.harness import probe as probe_mod  # noqa: E402
from eval.harness import schema_check  # noqa: E402
from eval.harness.adapters.base import BaseAdapter  # noqa: E402
from eval.harness.suites import smoke  # noqa: E402

PATTERN = "Avalon/build/bin/llama-server"

# Realistic values taken from the live host (2026-12-25 measurement).
VRAM_TOTAL = 51522830336
VRAM_USED = 50107269120
GTT_USED = 44429312
FDINFO_TOTAL_KIB = 48680268
MEM_AVAILABLE_KB = 33554432

LLAMA_CMDLINE = (
    b"/home/u/ubuntu-amd-ai-setup/engine-llamaccp-avalon/Avalon/build/bin/llama-server\x00"
    b"-m\x00Qwen4-35B-A3B.gguf\x00--api-key-file\x00/home/u/etc/api-key\x00"
    b"--port\x008080\x00--jinja\x00"
)


class _SymlinkUnavailable(Exception):
    pass


def build_tree(tmp: Path, pid: int = 4242, with_process: bool = True,
               with_renderd: bool = False, cmdline: bytes = LLAMA_CMDLINE) -> Path:
    """Create a fake /proc + /sys tree under ``tmp`` and return the root path."""
    proc = tmp / "proc"
    proc.mkdir(parents=True, exist_ok=True)
    (proc / "meminfo").write_text(
        "MemTotal:       62914560 kB\n"
        "MemFree:         2097152 kB\n"
        f"MemAvailable:   {MEM_AVAILABLE_KB} kB\n"
        "Buffers:          512000 kB\n"
        "Cached:          8388608 kB\n"
        "SwapTotal:       2097152 kB\n"
        "SwapFree:        2097152 kB\n",
        encoding="utf-8",
    )
    # DRM compute card + a connector node (must be skipped) + a broken card (skipped).
    card = tmp / "sys" / "class" / "drm" / "card0" / "device"
    card.mkdir(parents=True)
    (card / "mem_info_vram_total").write_text(f"{VRAM_TOTAL}\n", encoding="utf-8")
    (card / "mem_info_vram_used").write_text(f"{VRAM_USED}\n", encoding="utf-8")
    (card / "mem_info_gtt_used").write_text(f"{GTT_USED}\n", encoding="utf-8")
    connector = tmp / "sys" / "class" / "drm" / "card0-DP-1" / "device"
    connector.mkdir(parents=True)
    (connector / "mem_info_vram_total").write_text("123\n", encoding="utf-8")
    broken = tmp / "sys" / "class" / "drm" / "card1" / "device"
    broken.mkdir(parents=True)
    (broken / "mem_info_vram_total").write_text("999\n", encoding="utf-8")  # no used file

    if with_process:
        pdir = proc / str(pid)
        pdir.mkdir()
        (pdir / "cmdline").write_bytes(cmdline)
        (pdir / "status").write_text(
            "Name:\tllama-server\n"
            "VmRSS:\t29360128 kB\n"
            "VmSwap:\t0 kB\n"
            "VmSize:\t65000000 kB\n"
            "VmPeak:\t65100000 kB\n"
            "RssAnon:\t28000000 kB\n"
            "RssFile:\t1300000 kB\n"
            "RssShmem:\t60000 kB\n"
            "Mlocked:\t0 kB\n"
            "Threads:\t42\n",
            encoding="utf-8",
        )
        (pdir / "smaps_rollup").write_text(
            "Rss:\t29360128 kB\n"
            "Pss:\t29000000 kB\n"
            "Private_Clean:\t1000 kB\n"
            "Private_Dirty:\t29000000 kB\n"
            "Shared_Clean:\t2000 kB\n"
            "Shared_Dirty:\t3000 kB\n"
            "Anonymous:\t28000000 kB\n"
            "Locked:\t0 kB\n"
            "Swap:\t0 kB\n",
            encoding="utf-8",
        )
        (pdir / "smaps").write_text(
            # anonymous mapping, 1 GiB range, 1 GiB rss
            "7f0000000000-7f0040000000 rw-p 00000000 00:00 0 \n"
            "Size:\t1048576 kB\n"
            "Rss:\t1048576 kB\n"
            "Pss:\t1048576 kB\n"
            "Locked:\t0 kB\n"
            "Swap:\t0 kB\n"
            # file mapping, 2 MiB range, small rss
            "7ffff7a00000-7ffff7c00000 r-xp 00000000 08:01 123 /usr/lib/libfoo.so\n"
            "Size:\t2048 kB\n"
            "Rss:\t1000 kB\n"
            "Pss:\t1000 kB\n"
            "Locked:\t0 kB\n"
            "Swap:\t0 kB\n",
            encoding="utf-8",
        )
        if with_renderd:
            fd_dir = pdir / "fd"
            fd_dir.mkdir()
            fdinfo_dir = pdir / "fdinfo"
            fdinfo_dir.mkdir()
            try:
                (fd_dir / "7").symlink_to("/dev/dri/renderD128")
            except (OSError, NotImplementedError) as exc:  # Windows without privileges
                raise _SymlinkUnavailable(str(exc)) from exc
            (fdinfo_dir / "7").write_text(
                "pos:\t0\n"
                "flags:\t02100002\n"
                f"drm-total-vram:\t{FDINFO_TOTAL_KIB} KiB\n"
                "drm-shared-vram:\t0\n"
                f"drm-resident-vram:\t{FDINFO_TOTAL_KIB} KiB\n",
                encoding="utf-8",
            )
    return tmp


def make_adapter(pattern: str | None = PATTERN) -> BaseAdapter:
    cfg = {
        "endpoint": {"base_url": "http://127.0.0.1:1", "model": "test-model"},
        "suites": {"smoke": {}},
    }
    if pattern is not None:
        cfg["suites"]["smoke"]["probe"] = {"process_pattern": pattern}
    return BaseAdapter(cfg, client=None)


def make_row(outcome) -> dict:
    row = {
        "kind": "request",
        "run_id": "test/20261225-0000-smoke",
        "suite": "smoke",
        "case": "smoke",
        "trial": 0,
        "name": outcome.name,
        "checks": {
            "exact_input_pass": None,
            "output_length_pass": None,
            "retrieval_pass": None,
            "passed": bool(outcome.passed),
        },
        "error": outcome.error,
    }
    for field_name, value in (outcome.fields or {}).items():
        if value is not None:
            row[field_name] = value
    return row


class RedactArgsTests(unittest.TestCase):
    def test_inline_sensitive_flag_value_masked(self):
        args = ["vllm", "serve", "model", "--api-key", "abcd1234efgh5678", "--port", "8082"]
        self.assertEqual(
            probe_mod.redact_args(args),
            ["vllm", "serve", "model", "--api-key", "***", "--port", "8082"],
        )

    def test_equals_form_masked(self):
        args = ["--api-key=SEKRETVALUE", "--port=8082"]
        self.assertEqual(probe_mod.redact_args(args), ["--api-key=***", "--port=8082"])

    def test_api_key_file_path_preserved(self):
        args = ["llama-server", "--api-key-file", "/home/u/etc/api-key"]
        self.assertEqual(probe_mod.redact_args(args), args)

    def test_other_sensitive_flags_masked(self):
        for flag in ("--token", "--secret", "--password", "--credential"):
            with self.subTest(flag=flag):
                self.assertEqual(
                    probe_mod.redact_args([flag, "value"]), [flag, "***"],
                )

    def test_long_hex_token_fallback_masked(self):
        hex_token = "a1b2c3d4e5f60718293a4b5c"  # 24 hex chars
        self.assertEqual(probe_mod.redact_args(["--x", hex_token]), ["--x", "***hex***"])

    def test_short_hex_and_normal_tokens_preserved(self):
        args = ["--model", "qwen4-35b", "abc123", "--temperature", "0"]
        self.assertEqual(probe_mod.redact_args(args), args)


class ProbeCollectTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_find_pids_substring_match(self):
        build_tree(self.root)
        self.assertEqual(probe_mod.find_pids(PATTERN, root=str(self.root)), [4242])
        self.assertEqual(probe_mod.find_pids("no/such/process", root=str(self.root)), [])

    def test_find_pids_missing_proc_dir(self):
        self.assertEqual(probe_mod.find_pids(PATTERN, root=str(self.root / "nowhere")), [])

    def test_read_cmdline(self):
        build_tree(self.root)
        args = probe_mod.read_cmdline(4242, root=str(self.root))
        self.assertIsNotNone(args)
        self.assertIn("--api-key-file", args)
        self.assertIsNone(probe_mod.read_cmdline(9999, root=str(self.root)))

    def test_read_vram_cards_skips_connector_and_broken(self):
        build_tree(self.root)
        cards = probe_mod.read_vram_cards(root=str(self.root))
        self.assertEqual(list(cards.keys()), ["card0"])
        self.assertEqual(cards["card0"]["used_bytes"], VRAM_USED)
        self.assertEqual(cards["card0"]["total_bytes"], VRAM_TOTAL)
        self.assertEqual(cards["card0"]["gtt_used_bytes"], GTT_USED)

    def test_read_meminfo_kb_to_bytes(self):
        build_tree(self.root)
        mem = probe_mod.read_meminfo(root=str(self.root))
        self.assertEqual(mem["mem_available_bytes"], MEM_AVAILABLE_KB * 1024)
        self.assertEqual(mem["mem_total_bytes"], 62914560 * 1024)

    def test_read_proc_status(self):
        build_tree(self.root)
        status = probe_mod.read_proc_status(4242, root=str(self.root))
        self.assertEqual(status["vm_rss_bytes"], 29360128 * 1024)
        self.assertEqual(status["rss_anon_bytes"], 28000000 * 1024)
        self.assertEqual(status["threads"], 42)

    def test_read_smaps_rollup(self):
        build_tree(self.root)
        rollup = probe_mod.read_smaps_rollup(4242, root=str(self.root))
        self.assertEqual(rollup["rss_bytes"], 29360128 * 1024)
        self.assertEqual(rollup["private_dirty_bytes"], 29000000 * 1024)

    def test_read_smaps_top_grouping(self):
        build_tree(self.root)
        top = probe_mod.read_smaps_top(4242, root=str(self.root))
        self.assertEqual(len(top), 2)
        # sorted by rss desc: the 1 GiB anonymous mapping first
        self.assertEqual(top[0]["mapping"], "[anon]")
        self.assertEqual(top[0]["rss_bytes"], 1048576 * 1024)
        self.assertEqual(top[0]["size_bytes"], 0x40000000)
        self.assertEqual(top[1]["mapping"], "FILE libfoo.so")
        self.assertEqual(top[1]["rss_bytes"], 1000 * 1024)

    def test_fdinfo_parser_kib_to_bytes(self):
        info_path = self.root / "fdinfo-7"
        info_path.write_text(
            f"drm-total-vram:\t{FDINFO_TOTAL_KIB} KiB\n"
            "drm-shared-vram:\t0\n"
            f"drm-resident-vram:\t{FDINFO_TOTAL_KIB} KiB\n",
            encoding="utf-8",
        )
        parsed = probe_mod._parse_fdinfo_vram(str(info_path))
        self.assertEqual(parsed["total"], FDINFO_TOTAL_KIB * 1024)
        self.assertEqual(parsed["shared"], 0)
        self.assertEqual(parsed["resident"], FDINFO_TOTAL_KIB * 1024)

    def test_process_vram_via_symlink(self):
        try:
            build_tree(self.root, with_renderd=True)
        except _SymlinkUnavailable as exc:
            self.skipTest(f"os.symlink unavailable: {exc}")
        vram = probe_mod.read_process_vram(4242, root=str(self.root))
        self.assertIsNotNone(vram)
        self.assertEqual(vram["fd_count"], 1)
        self.assertEqual(vram["total_vram_bytes"], FDINFO_TOTAL_KIB * 1024)
        self.assertEqual(vram["resident_vram_bytes"], FDINFO_TOTAL_KIB * 1024)

    def test_process_vram_none_without_renderd(self):
        build_tree(self.root, with_renderd=False)  # no fd dir at all -> None (no symlink needed)
        self.assertIsNone(probe_mod.read_process_vram(4242, root=str(self.root)))

    def test_collect_full_evidence(self):
        try:
            build_tree(self.root, with_renderd=True)
        except _SymlinkUnavailable as exc:
            self.skipTest(f"os.symlink unavailable: {exc}")
        evidence = probe_mod.collect(PATTERN, root=str(self.root))
        self.assertEqual(evidence["found_pids"], [4242])
        self.assertEqual(evidence["pid"], 4242)
        self.assertIn("--api-key-file", evidence["cmdline"])  # path form is preserved (not secret)
        self.assertIn("/home/u/etc/api-key", evidence["cmdline"])
        self.assertEqual(evidence["errors"], [])
        self.assertIsNotNone(evidence["process_status"])
        self.assertIsNotNone(evidence["smaps_rollup"])
        self.assertTrue(evidence["smaps_top"])

    def test_collect_masks_inline_key(self):
        cmdline = (
            b"/home/u/engine-vllm-rocm/venv/bin/vllm\x00serve\x00"
            b"--api-key\x00deadbeefcafe1234567890ab\x00--port\x008082\x00"
        )
        build_tree(self.root, cmdline=cmdline)
        evidence = probe_mod.collect("venv/bin/vllm", root=str(self.root))
        self.assertIn("--api-key", evidence["cmdline"])
        self.assertIn("***", evidence["cmdline"])
        self.assertNotIn("deadbeefcafe1234567890ab", evidence["cmdline"])

    def test_collect_missing_process_still_returns_shape(self):
        build_tree(self.root)
        evidence = probe_mod.collect("no/such/process", root=str(self.root))
        self.assertEqual(evidence["found_pids"], [])
        self.assertIsNone(evidence["pid"])
        self.assertIsNone(evidence["cmdline"])
        self.assertTrue(evidence["errors"])
        # full key set always present (schema relies on it)
        for key in ("pattern", "found_pids", "pid", "cmdline", "vram_cards", "process_vram",
                    "meminfo", "process_status", "smaps_rollup", "smaps_top", "errors"):
            self.assertIn(key, evidence)

    def test_collect_empty_root_reports_all_missing(self):
        evidence = probe_mod.collect(PATTERN, root=str(self.root / "nothing"))
        self.assertEqual(evidence["found_pids"], [])
        self.assertEqual(evidence["vram_cards"], {})
        self.assertEqual(evidence["meminfo"], {})
        self.assertTrue(any("no process" in e for e in evidence["errors"]))
        self.assertTrue(any("mem_info_vram_total" in e for e in evidence["errors"]))
        self.assertTrue(any("MemAvailable" in e for e in evidence["errors"]))


class DeploymentProbeCheckTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        # Capture the real collect BEFORE it is patched below. Reading
        # probe_mod.collect inside collect_at_root would resolve to the patched
        # bound method itself (self-reference) and pass root= back into it.
        self._real_collect = probe_mod.collect

    def collect_at_root(self, pattern):
        return self._real_collect(pattern, root=str(self.root))

    def test_check_passes_with_fake_tree(self):
        # fd/renderD is not part of the pass criteria, so no symlink is needed here.
        build_tree(self.root)
        adapter = make_adapter()
        with mock.patch.object(probe_mod, "collect", self.collect_at_root):
            outcome = adapter.run_check("deployment_probe")
        self.assertTrue(outcome.passed, outcome.error)
        self.assertIn("probe", outcome.fields)
        self.assertEqual(outcome.fields["probe"]["pid"], 4242)
        # evidence must validate against the published request schema
        row = make_row(outcome)
        schema = schema_check.load_schema("request.schema.json")
        self.assertEqual(schema_check.validate(row, schema), [])

    def test_check_fails_but_attaches_evidence_when_process_missing(self):
        build_tree(self.root, with_process=False)  # no llama-server pid -> probe fails
        adapter = make_adapter()
        with mock.patch.object(probe_mod, "collect", self.collect_at_root):
            outcome = adapter.run_check("deployment_probe")
        self.assertFalse(outcome.passed)
        self.assertIn("not found", outcome.error)
        self.assertIn("probe", outcome.fields)  # failure keeps evidence
        row = make_row(outcome)
        schema = schema_check.load_schema("request.schema.json")
        self.assertEqual(schema_check.validate(row, schema), [])

    def test_check_requires_process_pattern_config(self):
        adapter = make_adapter(pattern=None)
        outcome = adapter.run_check("deployment_probe")
        self.assertFalse(outcome.passed)
        self.assertIn("process_pattern", outcome.error)

    def test_probe_field_allowed_in_smoke_rows(self):
        self.assertIn("probe", smoke.ALLOWED_ROW_FIELDS)

    def test_run_smoke_end_to_end_with_probe(self):
        build_tree(self.root)  # fd/renderD is not part of the pass criteria; no symlink needed
        key_file = self.root / "api-key"
        key_file.write_text("test-key\n", encoding="utf-8")
        cfg = {
            "engine": "engine-llamaccp-avalon",
            "adapter": "llamacpp",
            "endpoint": {"base_url": "http://127.0.0.1:1",
                         "api_key_file": str(key_file), "model": "test-model"},
            "limits": {"max_context": 262144, "max_streams": 1},
            "suites": {"smoke": {"enabled": True, "checks": ["deployment_probe"],
                                 "probe": {"process_pattern": PATTERN}}},
            "engine_meta": {"quant": "q4", "kv_dtype": "q8_0", "speculative": "mtp"},
        }
        with mock.patch.object(probe_mod, "collect", self.collect_at_root):
            summary, rows = smoke.run_smoke(cfg, "test/20261225-0000-smoke", "smoke")
        self.assertTrue(summary["checks"]["passed"], summary["checks"]["failed"])
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["name"], "deployment_probe")
        self.assertIn("probe", row)
        schema = schema_check.load_schema("request.schema.json")
        self.assertEqual(schema_check.validate(row, schema), [])
        # no secret material in the row
        self.assertNotIn("test-key", json.dumps(row))


if __name__ == "__main__":
    unittest.main()
