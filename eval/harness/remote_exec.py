"""Target-host evidence collection over SSH (no files written on the target).

Only the two things that genuinely require target-host ``/proc`` + ``/sys`` live
here:

* ``RemoteSampleFeed`` — 0.5 s VRAM / host-memory sample stream (used by
  ``sampler.ResourceSampler``), driven by feeding ``sampler.py`` source plus a
  small driver into ``python3 -u -`` on the target over a single SSH session.
* ``remote_probe`` — one-shot ``probe.collect(pattern)`` evidence for the
  ``smoke.deployment_probe`` check, fed into ``python3 -`` the same way.

``read_remote_key`` fetches the API key into memory (never printed / written).
All remote code is injected via stdin, so no harness files or temporary scripts
are uploaded to the GPU host.
"""
from __future__ import annotations

import json
import re
import shlex
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
_HARNESS_DIR = Path(__file__).resolve().parent
_REL_PATH_RE = re.compile(r"^[A-Za-z0-9._/-]+$")


def _remote_path(rel: str) -> str:
    """Resolve a config-relative path under remote $HOME, fail-closed on unsafe chars."""
    if not isinstance(rel, str) or not rel or ".." in rel.split("/"):
        raise ValueError(f"unsafe remote file path: {rel!r}")
    if rel.startswith("/"):
        return shlex.quote(rel)
    if not _REL_PATH_RE.match(rel):
        raise ValueError(f"unsafe remote file path: {rel!r}")
    return "$HOME/" + shlex.quote(rel)


def _ssh_text(target: str, remote_cmd: str, stdin_bytes: bytes | None = None,
              timeout: float = 60.0) -> str:
    proc = subprocess.run(["ssh", *SSH_OPTS, target, remote_cmd],
                          input=stdin_bytes, capture_output=True, timeout=timeout)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(f"ssh command failed (exit {proc.returncode}): {err or '(no stderr)'}")
    return proc.stdout.decode("utf-8", "replace")


def remote_hostname(target: str) -> str:
    return _ssh_text(target, "hostname", timeout=20.0).strip() or target


def read_remote_key(target: str, api_key_file: str | None) -> tuple[str | None, str | None]:
    """Read remote API key file into memory. Returns (key, error_reason)."""
    if not api_key_file:
        return None, "endpoint.api_key_file is empty"
    try:
        path = _remote_path(api_key_file)
    except ValueError as exc:
        return None, str(exc)
    try:
        raw = _ssh_text(target, f"cat {path}", timeout=20.0).strip()
    except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
        return None, f"cannot read remote api_key_file via ssh: {exc}"
    if not raw or raw.lower() == "none":
        return None, f"remote api_key_file is empty: {api_key_file}"
    return raw, None


def _probe_payload(pattern: str) -> bytes:
    source = (_HARNESS_DIR / "probe.py").read_text(encoding="utf-8")
    driver = (
        "\nimport json as _json\n"
        f"_pattern = {pattern!r}\n"
        "print(_json.dumps(collect(_pattern), ensure_ascii=False, separators=(',', ':')))\n"
    )
    return (source + driver).encode("utf-8")


def remote_probe(pattern: str, target: str) -> dict:
    """Run probe.collect(pattern) on the target host and return its evidence dict."""
    out = _ssh_text(target, "python3 -", stdin_bytes=_probe_payload(pattern), timeout=60.0)
    lines = [line.strip() for line in out.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError("remote probe produced no output")
    return json.loads(lines[-1])


_SAMPLER_DRIVER = """
import json as _json
import sys as _sys
import time as _time

_s = ResourceSampler(interval_s=INTERVAL)
while True:
    _s.sample_once()
    row = dict(_s._samples[-1]) if _s._samples else {}
    _s._samples.clear()
    row["ts"] = _time.time()
    _sys.stdout.write(_json.dumps(row, separators=(",", ":")) + "\\n")
    _sys.stdout.flush()
    _time.sleep(INTERVAL)
"""


class RemoteSampleFeed:
    """Continuous target-host resource sample feed over one long-lived SSH session.

    ``request_sample()`` forces an immediate sample (used for the trial baseline
    and final sample); ``window(start, end)`` returns all samples timestamped on
    the local clock within the trial/batch/round window, with bounded fallback
    when a window is shorter than the sampling interval.
    """

    def __init__(self, target: str, interval_s: float = 0.5, maxlen: int = 100000,
                 proc_factory=None):
        self.target = target
        self.interval_s = float(interval_s)
        self._maxlen = maxlen
        self._proc_factory = proc_factory
        self._proc = None
        self._reader = None
        self._stderr: deque[str] = deque(maxlen=50)
        self._samples: deque[tuple[float, dict]] = deque(maxlen=maxlen)
        self._cond = threading.Condition()
        self._started = False

    def _payload(self) -> bytes:
        source = (_HARNESS_DIR / "sampler.py").read_text(encoding="utf-8")
        return (source + f"\nINTERVAL = {self.interval_s!r}\n" + _SAMPLER_DRIVER).encode("utf-8")

    def _run_proc(self):
        cmd = ["ssh", *SSH_OPTS, self.target, "python3 -u -"]
        return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE)

    def _read_stdout(self):
        assert self._proc is not None and self._proc.stdout is not None
        for raw in self._proc.stdout:
            try:
                row = json.loads(raw.decode("utf-8", "replace"))
            except ValueError:
                continue
            if not isinstance(row, dict):
                continue
            ts = time.time()  # local arrival clock (matches suite start/stop timestamps)
            with self._cond:
                self._samples.append((ts, row))
                self._cond.notify_all()

    def _read_stderr(self):
        assert self._proc is not None and self._proc.stderr is not None
        for raw in self._proc.stderr:
            self._stderr.append(raw.decode("utf-8", "replace").strip())

    def start(self) -> "RemoteSampleFeed":
        if self._started:
            return self
        self._proc = self._proc_factory() if self._proc_factory else self._run_proc()
        # Close stdin so the remote `python3 -` interpreter finishes reading its
        # injected script and starts executing; samples arrive on stdout only.
        try:
            if self._proc.stdin:
                self._proc.stdin.write(self._payload())
                self._proc.stdin.flush()
                self._proc.stdin.close()
        except OSError as exc:
            raise RuntimeError(f"cannot inject remote collector: {exc}") from exc
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()
        self._started = True
        row = self.request_sample(timeout=15.0)
        if row is None:
            self.stop()
            raise RuntimeError(
                "remote resource collector failed to start: "
                + ("; ".join(self._stderr) or "no samples received")
            )
        return self

    def request_sample(self, timeout: float = 5.0) -> dict | None:
        """Return the freshest target-host sample (≤ interval_s old), or wait for one."""
        if not self._started:
            return None
        with self._cond:
            deadline = time.monotonic() + max(timeout, self.interval_s + 2.0)
            while not self._samples:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cond.wait(timeout=remaining)
            return dict(self._samples[-1][1])

    def window(self, start_ts: float, end_ts: float) -> list[dict]:
        """Samples inside [start_ts - 0.05, end_ts + 0.05], with nearest fallback."""
        with self._cond:
            items = list(self._samples)
        lo, hi = start_ts - 0.05, end_ts + 0.05
        inside = [row for ts, row in items if lo <= ts <= hi]
        if inside:
            return inside
        if not items:
            return []
        mid = (start_ts + end_ts) / 2
        return [dict(min(items, key=lambda it: abs(it[0] - mid))[1])]

    def stop(self) -> None:
        if not self._started:
            return
        self._started = False
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.close()
            except OSError:
                pass
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
            for pipe in (proc.stdout, proc.stderr):
                try:
                    if pipe:
                        pipe.close()
                except OSError:
                    pass
