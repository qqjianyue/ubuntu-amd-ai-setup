"""Offline tests for the shared startup resource gate (scripts/resource-gate.sh).

The gate is the single source of truth for the pre-start VRAM/RAM check shared by all
three engine start paths. These tests drive it with bash against a fake /proc + /sys
tree (via RESOURCE_GATE_ROOT).

Requires a working bash. On Windows a bare "bash" can resolve to the WSL launcher
(CreateProcess searches the Windows system directory before PATH), so candidates are
probed and only an MSYS bash (Git Bash) is accepted; the whole module is skipped when
no suitable bash is found.

Run from the repo root:
    python -m unittest discover -s eval/tests -t . -p "test_*.py" -v
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
GATE_SH = REPO_ROOT / "scripts" / "resource-gate.sh"


def _find_bash() -> str | None:
    """Return a bash that actually runs and, on Windows, identifies as MSYS (Git Bash)."""
    if os.name != "nt":
        return shutil.which("bash")
    candidates: list[str | None] = [shutil.which("bash")]
    for base in (os.environ.get("PROGRAMFILES"), os.environ.get("ProgramFiles(x86)"),
                 os.environ.get("LOCALAPPDATA")):
        if base:
            candidates.append(os.path.join(base, "Git", "bin", "bash.exe"))
    for cand in candidates:
        if not cand or not os.path.exists(cand):
            continue
        try:
            proc = subprocess.run([cand, "-c", "uname -s"], capture_output=True,
                                  text=True, timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if proc.returncode == 0 and any(k in proc.stdout for k in ("MINGW", "MSYS", "CYGWIN")):
            return cand
    return None


BASH = _find_bash()

# Fake tree values: VRAM total 51522830336 - used 49648234496 -> ~1.75 GiB free;
# MemAvailable 33554432 kB = 32 GiB.
VRAM_TOTAL = 51522830336
VRAM_USED = 49648234496
MEM_AVAILABLE_KB = 33554432


@unittest.skipUnless(BASH, "no usable bash (on Windows: Git Bash required)")
class ResourceGateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        card = self.root / "sys" / "class" / "drm" / "card1" / "device"
        card.mkdir(parents=True)
        (card / "mem_info_vram_used").write_text(f"{VRAM_USED}\n", encoding="utf-8")
        (card / "mem_info_vram_total").write_text(f"{VRAM_TOTAL}\n", encoding="utf-8")
        (card / "mem_info_gtt_used").write_text("1073741824\n", encoding="utf-8")
        (self.root / "proc").mkdir()
        (self.root / "proc" / "meminfo").write_text(
            "MemTotal:       62914560 kB\n"
            "MemFree:         2097152 kB\n"
            f"MemAvailable:   {MEM_AVAILABLE_KB} kB\n"
            "Buffers:          512000 kB\n"
            "Cached:          8388608 kB\n"
            "SwapTotal:       2097152 kB\n"
            "SwapFree:        2097152 kB\n",
            encoding="utf-8",
        )

    def run_bash(self, script: str, lib_only: bool = False, env_extra: dict | None = None,
                 stdin: str | None = None, root: str | None = None):
        env = dict(os.environ)
        env["RESOURCE_GATE_ROOT"] = root if root is not None else str(self.root)
        env.pop("MIN_FREE_VRAM_GIB", None)
        env.pop("MIN_FREE_RAM_GIB", None)
        if lib_only:
            env["RESOURCE_GATE_LIB_ONLY"] = "1"
        else:
            env.pop("RESOURCE_GATE_LIB_ONLY", None)
        if env_extra:
            env.update(env_extra)
        return subprocess.run([BASH, "-c", script], capture_output=True, text=True,
                              encoding="utf-8", env=env, input=stdin, timeout=60)

    def run_stream(self, stream: str, root: str | None = None, env_extra: dict | None = None):
        """Actually execute ``stream`` as a bash script via ``bash -s`` (not echo it).

        This is the shape lib.sh feeds to the remote host: a LIB_ONLY marker line, the
        full gate source, then the caller's commands. ``cat`` would only echo the source
        back, so assertions on executed output must run the stream for real.
        """
        env = dict(os.environ)
        env["RESOURCE_GATE_ROOT"] = root if root is not None else str(self.root)
        env.pop("MIN_FREE_VRAM_GIB", None)
        env.pop("MIN_FREE_RAM_GIB", None)
        env.pop("RESOURCE_GATE_LIB_ONLY", None)
        if env_extra:
            env.update(env_extra)
        return subprocess.run([BASH, "-s"], capture_output=True, text=True,
                              encoding="utf-8", env=env, input=stream, timeout=60)

    def gate(self, args: str, **kwargs):
        gate_path = GATE_SH.as_posix()
        return self.run_bash(f'. "{gate_path}" && resource_gate {args}', **kwargs)

    # ---------------------------------------------------------------- basics
    def test_source_defines_functions_without_output(self):
        gate_path = GATE_SH.as_posix()
        proc = self.run_bash(
            f'. "{gate_path}" && declare -f resource_gate resource_gate_measure '
            f'resource_gate_root_prefix >/dev/null 2>&1 && echo SOURCED'
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "SOURCED")  # sourcing prints nothing else
        self.assertEqual(proc.stderr, "")

    def test_thresholds_satisfied_passes(self):
        proc = self.gate("1 30")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("resource gate: OK", proc.stdout)

    def test_vram_shortage_refuses_with_reason(self):
        proc = self.gate("5 30")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("空闲显存不足", proc.stderr)

    def test_ram_shortage_refuses_with_reason(self):
        proc = self.gate("1 40")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("空闲内存不足", proc.stderr)

    # ---------------------------------------------------------------- fail-closed
    def test_missing_thresholds_fail_closed(self):
        proc = self.gate("")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("阈值缺失或非法", proc.stderr)

    def test_invalid_threshold_fail_closed(self):
        proc = self.gate("abc 30")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("阈值缺失或非法", proc.stderr)

    def test_env_var_thresholds_used_when_no_args(self):
        proc = self.gate("", env_extra={"MIN_FREE_VRAM_GIB": "1", "MIN_FREE_RAM_GIB": "30"})
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_unreadable_vram_fail_closed(self):
        empty = self.root / "empty-nosysfs"
        (empty / "proc").mkdir(parents=True)
        shutil.copy(self.root / "proc" / "meminfo", empty / "proc" / "meminfo")
        proc = self.gate("1 30", root=str(empty))
        self.assertEqual(proc.returncode, 1)
        self.assertIn("读不到显存", proc.stderr)

    def test_unreadable_meminfo_fail_closed(self):
        empty = self.root / "empty-nomem"
        card = empty / "sys" / "class" / "drm" / "card1" / "device"
        card.mkdir(parents=True)
        for name in ("mem_info_vram_used", "mem_info_vram_total"):
            shutil.copy(self.root / "sys" / "class" / "drm" / "card1" / "device" / name,
                        card / name)
        proc = self.gate("1 30", root=str(empty))
        self.assertEqual(proc.returncode, 1)
        self.assertIn("读不到内存", proc.stderr)

    # ---------------------------------------------------------------- self-check mode
    def test_direct_exec_without_args_prints_resources(self):
        proc = subprocess.run([BASH, str(GATE_SH)], capture_output=True, text=True,
                              encoding="utf-8", timeout=60,
                              env={**dict(os.environ),
                                   "RESOURCE_GATE_ROOT": str(self.root),
                                   "RESOURCE_GATE_LIB_ONLY": ""})
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("VRAM:", proc.stdout)
        self.assertIn("RAM:", proc.stdout)
        self.assertIn("(MemAvailable)", proc.stdout)

    def test_direct_exec_one_arg_is_usage_error(self):
        proc = subprocess.run([BASH, str(GATE_SH), "5"], capture_output=True, text=True,
                              encoding="utf-8", timeout=60,
                              env={**dict(os.environ),
                                   "RESOURCE_GATE_ROOT": str(self.root),
                                   "RESOURCE_GATE_LIB_ONLY": ""})
        self.assertEqual(proc.returncode, 2)
        self.assertIn("两个阈值", proc.stderr)

    # ---------------------------------------------------------------- injection streams
    def test_injected_stream_defines_usable_functions(self):
        # Same shape as the lib.sh injection: LIB_ONLY marker + full gate source + caller.
        gate_text = GATE_SH.read_text(encoding="utf-8")
        stream = f"RESOURCE_GATE_LIB_ONLY=1\n{gate_text}\nresource_gate 1 30 && echo INJECT_OK\n"
        proc = self.run_stream(stream)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("INJECT_OK", proc.stdout)
        self.assertNotIn("(MemAvailable)", proc.stdout)  # self-check must not fire
        self.assertIn("resource gate: OK", proc.stdout)  # gate actually ran against fake tree

    def test_injected_stream_survives_missing_trailing_newline(self):
        # Defensive: even when the gate file has no trailing newline, the caller's
        # defensive blank line keeps the stream parseable.
        gate_text = GATE_SH.read_text(encoding="utf-8").rstrip("\n")
        stream = f"RESOURCE_GATE_LIB_ONLY=1\n{gate_text}\n\nresource_gate 1 30 && echo INJECT_OK\n"
        proc = self.run_stream(stream)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("INJECT_OK", proc.stdout)
        self.assertIn("resource gate: OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
