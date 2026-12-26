"""Canonical single-stream metric formulas, rounding, aggregation and Prometheus parsing.

Field semantics and formulas follow eval/SPEC.md §4. Adapters only extract raw facts;
this module is the single implementation of the formulas used by all engines.
"""
from __future__ import annotations

import math
import re
import statistics

# Rounding digits per eval/SPEC.md §4: tok/s 1 decimal (decode may use 2),
# *_s 3 decimals, ratios 4 decimals, GiB 2 decimals. Explicit unit conversions
# (mean_accept_len tok/step) use 3 decimals.
METRIC_DIGITS = {
    "prefill_tok_s": 1,
    "decode_tok_s": 2,
    "decode_step_tok_s": 2,
    "e2e_tok_s": 1,
    "ttft_s": 3,
    "client_wall_s": 3,
    "draft_accept_rate": 4,
    "mean_accept_len": 3,
    # raw spec-decode counts aggregated by spec_stats (whole numbers; median may be .5)
    "draft_steps": 0,
    "draft_n": 0,
    "draft_n_accepted": 0,
    "vram_peak_gib": 2,
    "vram_total_gib": 2,
    "mem_avail_min_gib": 2,
    # baseline / delta resource metrics (SPEC §4, Plan B)
    "vram_before_gib": 2,
    "vram_peak_delta_gib": 2,
    "mem_avail_before_gib": 2,
    "mem_avail_drop_gib": 2,
    # concurrency batch metrics (SPEC §4 / §6.4)
    "aggregate_tok_s": 1,
    "aggregate_prefill_tok_s": 1,
    "per_stream_tok_s": 1,
    "latency_mean_s": 3,
    "latency_max_s": 3,
}

# Order of concurrency batch-summary stats in summary.cases[].stats.
CONCURRENCY_BATCH_FIELDS = (
    "aggregate_tok_s",
    "aggregate_prefill_tok_s",
    "per_stream_tok_s",
    "latency_mean_s",
    "latency_max_s",
)

# Order of metric keys in summary.cases[].stats (only non-empty metrics are emitted).
STAT_FIELDS = (
    "prefill_tok_s",
    "decode_tok_s",
    "decode_step_tok_s",
    "e2e_tok_s",
    "ttft_s",
    "client_wall_s",
    "draft_accept_rate",
    "mean_accept_len",
    "vram_peak_gib",
    "vram_total_gib",
    "mem_avail_min_gib",
    "vram_before_gib",
    "vram_peak_delta_gib",
    "mem_avail_before_gib",
    "mem_avail_drop_gib",
)

# Raw byte fields on request rows -> GiB stats fields (SPEC §4).
_RESOURCE_GIB_FIELDS = {
    "vram_peak_gib": "vram_peak_bytes",
    "vram_total_gib": "vram_total_bytes",
    "vram_before_gib": "vram_before_bytes",
    "mem_avail_min_gib": "mem_available_min_bytes",
    "mem_avail_before_gib": "mem_available_before_bytes",
}

# Derived deltas: (high_field, low_field) on the request row, (high - low) / 2^30.
_RESOURCE_DELTA_FIELDS = {
    "vram_peak_delta_gib": ("vram_peak_bytes", "vram_before_bytes"),
    "mem_avail_drop_gib": ("mem_available_before_bytes", "mem_available_min_bytes"),
}


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_byte_count(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def resource_stat_value(row: dict, field: str):
    """Derive one resource stats value (GiB, 2 decimals) from raw request-row bytes.

    Returns None for unknown fields or when the required raw bytes are missing/null.
    ``vram_*`` fields use the max-over-cards semantics of ``vram_peak_bytes``;
    per-card details stay on the request row's ``vram_cards``.
    """
    if field in _RESOURCE_GIB_FIELDS:
        raw = row.get(_RESOURCE_GIB_FIELDS[field])
        return round(raw / (2 ** 30), 2) if _is_byte_count(raw) else None
    if field in _RESOURCE_DELTA_FIELDS:
        high_field, low_field = _RESOURCE_DELTA_FIELDS[field]
        high = row.get(high_field)
        low = row.get(low_field)
        if _is_byte_count(high) and _is_byte_count(low):
            return round((high - low) / (2 ** 30), 2)
        return None
    return None


def collect_stat_values(rows: list[dict], field: str) -> list:
    """Collect non-null per-row samples for one STAT_FIELDS key (SPEC §4)."""
    if field in _RESOURCE_GIB_FIELDS or field in _RESOURCE_DELTA_FIELDS:
        values = []
        for row in rows:
            value = resource_stat_value(row, field)
            if value is not None:
                values.append(value)
        return values
    return [
        row[field] for row in rows
        if row.get(field) is not None
        and isinstance(row[field], (int, float))
        and not isinstance(row[field], bool)
    ]


def prefill_tok_s(prompt_n, prefill_ms):
    if not _is_number(prompt_n) or not _is_number(prefill_ms) or prefill_ms <= 0:
        return None
    return prompt_n / (prefill_ms / 1000.0)


def decode_tok_s(predicted_n, decode_ms):
    if not _is_number(predicted_n) or not _is_number(decode_ms) or decode_ms <= 0:
        return None
    return predicted_n / (decode_ms / 1000.0)


def true_decode_steps(predicted_n, accepted):
    if not _is_number(predicted_n) or not _is_number(accepted):
        return None
    if predicted_n < 0 or accepted < 0:
        return None
    return max(int(predicted_n) - int(accepted), 0)


def decode_step_tok_s(predicted_n, accepted, decode_ms):
    steps = true_decode_steps(predicted_n, accepted)
    if steps is None or not _is_number(decode_ms) or decode_ms <= 0:
        return None
    return steps / (decode_ms / 1000.0)


def e2e_tok_s(predicted_n, wall_s):
    if not _is_number(predicted_n) or not _is_number(wall_s) or wall_s <= 0:
        return None
    return predicted_n / wall_s


def draft_accept_rate(accepted, draft_n):
    if not _is_number(accepted) or not _is_number(draft_n) or draft_n <= 0:
        return None
    return accepted / draft_n


def mean_accept_len(predicted_n, accepted, draft_steps=None):
    """Mean tokens per target forward step.

    timings engines (draft_steps=None): predicted_n / (predicted_n - accepted).
    metrics engines (vLLM): 1 + accepted / draft_steps.
    """
    if not _is_number(predicted_n) or not _is_number(accepted):
        return None
    if draft_steps is not None:
        if not _is_number(draft_steps) or draft_steps <= 0:
            return None
        return 1.0 + accepted / draft_steps
    steps = true_decode_steps(predicted_n, accepted)
    if not steps:
        return None
    return predicted_n / steps


def round_metric(name: str, value):
    if value is None:
        return None
    digits = METRIC_DIGITS.get(name, 3)
    return round(float(value), digits)


def round_ms(value):
    if value is None:
        return None
    return int(round(float(value)))


def aggregate(values, digits: int) -> dict:
    """Return {median,min,max,mean,n} over non-None values (empty -> all null, n=0)."""
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return {"median": None, "min": None, "max": None, "mean": None, "n": 0}
    return {
        "median": round(statistics.median(vals), digits),
        "min": round(min(vals), digits),
        "max": round(max(vals), digits),
        "mean": round(statistics.mean(vals), digits),
        "n": len(vals),
    }


_PROM_LINE_RE = re.compile(
    r"^([A-Za-z_:][A-Za-z0-9_:]*)(?:\{([^}]*)\})?\s+(\S+)(?:\s+\S+)?$"
)
_POSITION_RE = re.compile(r'(?:^|,)\s*position="([0-9]+)"\s*(?:,|$)')


def parse_prometheus_labelled(text: str) -> dict:
    """Parse Prometheus text into ``{metric_name: {raw_labels: summed_value}}``.

    Values with the same metric name and identical label string are summed.
    NaN/Inf samples, comments and timestamps are ignored (same as parse_prometheus).
    """
    totals: dict = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _PROM_LINE_RE.match(line)
        if not match:
            continue
        try:
            value = float(match.group(3))
        except ValueError:
            continue
        if math.isnan(value) or math.isinf(value):
            continue
        labels = match.group(2) or ""
        bucket = totals.setdefault(match.group(1), {})
        bucket[labels] = bucket.get(labels, 0.0) + value
    return totals


def prometheus_positions(labelled: dict, metric_name: str) -> dict:
    """Return ``{position_int: value}`` for a labelled counter (empty if absent)."""
    bucket = labelled.get(metric_name)
    if not bucket:
        return {}
    positions: dict = {}
    for labels, value in bucket.items():
        match = _POSITION_RE.search(labels)
        if match:
            position = int(match.group(1))
            positions[position] = positions.get(position, 0.0) + value
    return positions


def parse_prometheus(text: str) -> dict:
    """Parse Prometheus text exposition into {metric_name: summed_value}.

    Lines with labels (``name{...} value``) are summed across labels; timestamps are
    ignored; NaN/Inf samples are skipped; comments/blank lines are ignored.
    Assumes one vLLM server/model series per endpoint (single engine per port); with
    multiple engines/models on one endpoint the summed delta can exceed 1 and the
    trial fails loudly as contaminated instead of silently misreporting.
    """
    return {
        name: sum(labels.values())
        for name, labels in parse_prometheus_labelled(text).items()
    }
