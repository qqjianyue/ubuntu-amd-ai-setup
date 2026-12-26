"""Background VRAM / host-memory sampler shared by all suites.

Reads /sys/class/drm/card*/device/mem_info_vram_{used,total} and /proc/meminfo.
On hosts without those files (e.g. local unit tests on Windows) every reading is
None; the fields are then omitted from results instead of being reported as 0.

The first sample (taken synchronously by start(), before the request/batch/round
starts) is the baseline for ``vram_before_bytes`` / ``mem_available_before_bytes``
and each card's ``before_bytes``. Per-card peaks/totals are exposed via
``vram_cards_summary()``; the top-level peak/total fields stay max-over-cards
(backward compatible with single-GPU results).
"""
from __future__ import annotations

import glob
import threading
import time
from pathlib import Path

try:
    from . import runtime
except ImportError:  # injected as a standalone script on the target host
    runtime = None

VRAM_GLOB = "/sys/class/drm/card*/device/mem_info_vram_used"
MEMINFO_PATH = "/proc/meminfo"


def _read_int(path: str):
    try:
        with open(path, "r", encoding="ascii", errors="ignore") as f:
            return int(f.read().strip())
    except Exception:  # noqa: BLE001
        return None


def _mem_available_bytes():
    try:
        with open(MEMINFO_PATH, "r", encoding="ascii", errors="ignore") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except Exception:  # noqa: BLE001
        return None
    return None


def _card_name(path: str) -> str:
    p = Path(path)
    name = p.parent.parent.name
    return name or p.parent.name or path


class ResourceSampler:
    def __init__(self, interval_s: float = 0.5, feed=None):
        self.interval_s = float(interval_s)
        ctx = runtime.get() if runtime is not None else None
        # In local split mode the suites call ResourceSampler() with no args;
        # pick up the target-host sample feed from the runtime context.
        self.feed = feed if feed is not None else (
            ctx.sample_feed if ctx is not None and ctx.mode == "local" else None
        )
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = None
        self._samples: list[dict] = []
        self._feed_start: float | None = None
        try:
            self._vram_paths = [
                (used, used.replace("mem_info_vram_used", "mem_info_vram_total"))
                for used in sorted(glob.glob(VRAM_GLOB))
            ]
        except Exception:  # noqa: BLE001
            self._vram_paths = []

    def sample_once(self) -> None:
        row: dict = {}
        cards: dict = {}
        for used_path, total_path in self._vram_paths:
            used = _read_int(used_path)
            if used is None:
                continue
            card: dict = {"used": used}
            total = _read_int(total_path)
            if total is not None:
                card["total"] = total
            cards[_card_name(used_path)] = card
        if cards:
            row["vram_cards"] = cards
            row["vram_used"] = max(entry["used"] for entry in cards.values())
            totals = [entry["total"] for entry in cards.values() if "total" in entry]
            if totals:
                row["vram_total"] = max(totals)
        mem = _mem_available_bytes()
        if mem is not None:
            row["mem_available"] = mem
        with self._lock:
            self._samples.append(row)

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            self.sample_once()

    def start(self) -> "ResourceSampler":
        if self.feed is not None:
            self._feed_start = time.time()
            row = self.feed.request_sample()
            with self._lock:
                self._samples = [row] if row else []
            return self
        self.sample_once()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self.feed is not None:
            row = self.feed.request_sample()
            start_ts = self._feed_start if self._feed_start is not None else time.time()
            rows = self.feed.window(start_ts, time.time())
            if not rows and row:
                rows = [row]
            with self._lock:
                self._samples = rows
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.sample_once()

    @property
    def samples(self) -> list[dict]:
        with self._lock:
            return list(self._samples)

    def _baseline(self) -> dict:
        samples = self.samples
        return samples[0] if samples else {}

    def vram_before_bytes(self):
        return self._baseline().get("vram_used")

    def mem_available_before_bytes(self):
        return self._baseline().get("mem_available")

    def vram_peak_bytes(self):
        vals = [s["vram_used"] for s in self.samples if "vram_used" in s]
        return max(vals) if vals else None

    def vram_total_bytes(self):
        vals = [s["vram_total"] for s in self.samples if "vram_total" in s]
        return max(vals) if vals else None

    def mem_available_min_bytes(self):
        vals = [s["mem_available"] for s in self.samples if "mem_available" in s]
        return min(vals) if vals else None

    def vram_cards_summary(self):
        """Per-card ``{card: {before_bytes, peak_bytes, total_bytes}}`` (None if no cards)."""
        samples = self.samples
        if not samples:
            return None
        baseline_cards = samples[0].get("vram_cards") or {}
        names = sorted({name for s in samples for name in (s.get("vram_cards") or {})})
        summary: dict = {}
        for name in names:
            before = (baseline_cards.get(name) or {}).get("used")
            peaks: list[int] = []
            totals: list[int] = []
            for sample in samples:
                entry = (sample.get("vram_cards") or {}).get(name)
                if not entry:
                    continue
                if entry.get("used") is not None:
                    peaks.append(entry["used"])
                if entry.get("total") is not None:
                    totals.append(entry["total"])
            summary[name] = {
                "before_bytes": before,
                "peak_bytes": max(peaks) if peaks else None,
                "total_bytes": max(totals) if totals else None,
            }
        return summary or None
