#!/usr/bin/env python3
"""把 Avalon config/llm.conf 的 (ctx_size, parallel_slots) 对齐到对应的基线 overlay。

配置分两层：``config/eval.json``（基线无关的能力声明）+ ``config/baselines/<name>.json``
（随部署变化的 profile / limits / concurrency.levels）。本脚本不再盲目改某一个固定文件，
而是：

1. 读 llm.conf 的 ``ctx_size`` / ``parallel_slots`` / ``kv_unified`` / ``cache_ram``；
2. 在 ``config/baselines/`` 里找 ``llm_conf`` 指纹唯一匹配的 overlay（overlay 声明了哪些键就比哪些
   键；找不到或匹配到多份都报错，要求显式造/改一份基线）。kv_unified 与 cache_ram 参与指纹，是因为
   同一 (ctx_size, parallel_slots) 可以派生出多份基线 —— 例如 H（2 slot、非 unified、cache_ram 16384）
   与 I（2 slot、-kvu、cache_ram 0）；
3. 校验该 overlay 的 ``limits.max_context`` 必须等于该档"单请求可达上下文"：非 unified 为
   ``ctx_size // parallel_slots``，``kv_unified=1`` 时为 ``ctx_size``（unified 下 n_ctx_seq = n_ctx，
   KV 池整宽可被单个请求吃满），不一致直接报错（防止"配置文件写的和实测跑的不是一回事"）；
4. 只改 ``limits.max_streams`` 一行（保持原文件内联格式），并把 ``config/baselines/active`` 指向它。

部署/重启 Avalon（05-install-service.sh / start-once.sh / restart-service.sh）成功后由
lib.sh 的 sync_eval_config 调用。

用法（默认路径相对本脚本所在目录）：
    python3 scripts/sync-eval-config.py
    python3 scripts/sync-eval-config.py --conf path/llm.conf --baselines-dir path/baselines

退出码：0 成功（含值一致无需改写、parallel_slots=auto 给出警告不改写）；1 配置缺失/非法/写失败/无唯一匹配。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

_INT_RE = re.compile(r"^[0-9]+$")


class AutoSlots(Exception):
    """llama-server 自决 slot 数，overlay 无从对齐。"""


def parse_conf_value(text: str, key: str):
    """Read a key=value pair from llm.conf (same rules as lib.sh conf_get)."""
    for raw in text.splitlines():
        line = raw.rstrip("\r").strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        if name.strip() == key:
            return value.strip().strip('"').strip("'")
    return None


def conf_fingerprint(conf_path: Path) -> dict:
    """Return the llm.conf fingerprint dict; raises AutoSlots or RuntimeError(用户可读消息).

    Keys: ctx_size / parallel_slots (必填) / kv_unified (缺省 0) / cache_ram (缺省 None)。
    kv_unified 与 cache_ram 参与指纹是因为同一 (ctx_size, parallel_slots) 可以派生出多份基线
    （典型：H = 2 slot + 非 unified，I = 2 slot + -kvu，两者 ctx/slots 完全相同）。
    """
    text = conf_path.read_text(encoding="utf-8", errors="replace")
    slots_raw = parse_conf_value(text, "parallel_slots")
    ctx_raw = parse_conf_value(text, "ctx_size")
    if slots_raw is None or slots_raw == "":
        raise RuntimeError(f"parallel_slots not found in {conf_path}")
    if slots_raw == "auto":
        raise AutoSlots()
    if not _INT_RE.match(slots_raw) or int(slots_raw) < 1:
        raise RuntimeError(f"invalid parallel_slots={slots_raw!r} (expected positive integer or auto)")
    if ctx_raw is None or not _INT_RE.match(ctx_raw) or int(ctx_raw) < 1:
        raise RuntimeError(f"invalid ctx_size={ctx_raw!r} in {conf_path}")

    kv_raw = parse_conf_value(text, "kv_unified") or ""
    if kv_raw in ("", "0", "off", "false"):
        kv_unified = 0
    elif kv_raw in ("1", "on", "true"):
        kv_unified = 1
    else:
        raise RuntimeError(f"invalid kv_unified={kv_raw!r} (expected 0/1 or empty)")

    cache_raw = parse_conf_value(text, "cache_ram")
    if cache_raw is None or cache_raw == "":
        cache_ram = None
    elif re.match(r"^-?[0-9]+$", cache_raw) and int(cache_raw) >= -1:
        cache_ram = int(cache_raw)
    else:
        raise RuntimeError(f"invalid cache_ram={cache_raw!r} (expected integer >= -1 or empty)")

    return {
        "ctx_size": int(ctx_raw),
        "parallel_slots": int(slots_raw),
        "kv_unified": kv_unified,
        "cache_ram": cache_ram,
    }


def load_overlays(bdir: Path) -> list[tuple[Path, dict]]:
    out = []
    for path in sorted(bdir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise RuntimeError(f"invalid JSON in {path}: {exc}")
        out.append((path, data))
    return out


def _fingerprint_fields(data: dict) -> dict:
    return {k: v for k, v in (data.get("llm_conf") or {}).items() if k != "file"}


def match_overlay(overlays, fp: dict) -> tuple[Path, dict]:
    """overlay 里声明过的指纹键必须与 conf 完全一致；未声明的键不参与匹配。"""
    hits = []
    for path, data in overlays:
        declared = _fingerprint_fields(data)
        if all(fp.get(key) == value for key, value in declared.items()):
            hits.append((path, data))
    shown = ", ".join(f"{k}={fp.get(k)}" for k in ("ctx_size", "parallel_slots", "kv_unified", "cache_ram"))
    if len(hits) == 1:
        return hits[0]
    names = ", ".join(p.stem for p, _ in overlays) or "(none)"
    if not hits:
        raise RuntimeError(
            f"no baseline overlay matches llm.conf ({shown}); "
            f"available baselines: {names} — add config/baselines/<name>.json with that llm_conf fingerprint")
    raise RuntimeError(
        f"ambiguous baseline overlay match for {shown}: " + ", ".join(p.stem for p, _ in hits)
        + " — keep exactly one overlay per llm.conf fingerprint")


def rewrite_max_streams(path: Path, raw_text: str, value: int) -> str:
    """Replace only the max_streams integer inside the top-level limits object."""
    limits_re = re.compile(r'("limits"\s*:\s*\{)([^{}]*)(\})', re.DOTALL)
    blocks = list(limits_re.finditer(raw_text))
    if len(blocks) != 1:
        raise RuntimeError(f"could not locate a unique limits object in {path}")
    block = blocks[0]
    inner = block.group(2)
    field_re = re.compile(r'("max_streams"\s*:\s*)([0-9]+)')
    if len(list(field_re.finditer(inner))) != 1:
        raise RuntimeError(f"could not locate a unique limits.max_streams integer in {path}")
    new_inner = field_re.sub(lambda m: m.group(1) + str(value), inner, count=1)
    new_text = raw_text[:block.start(2)] + new_inner + raw_text[block.end(2):]
    expected = json.loads(raw_text)
    expected["limits"]["max_streams"] = value
    try:
        updated = json.loads(new_text)
    except ValueError as exc:
        raise RuntimeError(f"rewritten JSON would be invalid: {exc}")
    if updated != expected:
        raise RuntimeError(f"rewrite of {path} changed unexpected content; aborting")
    return new_text


def set_active(bdir: Path, name: str) -> None:
    marker = bdir / "active"
    current = marker.read_text(encoding="utf-8").strip() if marker.is_file() else None
    if current == name:
        return
    with open(marker, "w", encoding="utf-8", newline="\n") as f:
        f.write(name + "\n")
    print(f"active baseline -> {name} ({marker})")


def main(argv=None) -> int:
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--conf", default=str(base.parent / "config" / "llm.conf"))
    parser.add_argument("--baselines-dir", dest="baselines_dir",
                        default=str(base.parent / "config" / "baselines"))
    args = parser.parse_args(argv)
    conf_path = Path(args.conf)
    bdir = Path(args.baselines_dir)
    if not conf_path.is_file():
        print(f"ERROR: missing {conf_path}", file=sys.stderr)
        return 1
    if not bdir.is_dir():
        print(f"ERROR: missing baselines directory {bdir}", file=sys.stderr)
        return 1

    try:
        fp = conf_fingerprint(conf_path)
    except AutoSlots:
        print(
            "WARN: parallel_slots=auto — runtime slot count is decided by llama-server; "
            "baseline overlays left unchanged",
            file=sys.stderr,
        )
        return 0
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    try:
        overlays = load_overlays(bdir)
        overlay_path, overlay = match_overlay(overlays, fp)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    ctx_size, slots = fp["ctx_size"], fp["parallel_slots"]
    limits = overlay.get("limits") or {}
    # unified 下 n_ctx_seq = n_ctx（src/llama-context.cpp:448），单请求可吃满整个池；
    # 非 unified 每槽只有 ctx_size // slots。
    per_req_ctx = ctx_size if fp["kv_unified"] == 1 else ctx_size // slots
    if limits.get("max_context") != per_req_ctx:
        print(
            f"ERROR: {overlay_path} declares limits.max_context={limits.get('max_context')!r} but "
            f"llm.conf implies per-request ctx = {per_req_ctx} "
            f"(ctx_size={ctx_size}, parallel_slots={slots}, kv_unified={fp['kv_unified']})",
            file=sys.stderr,
        )
        return 1

    name = overlay.get("baseline") or overlay_path.stem
    raw_text = overlay_path.read_text(encoding="utf-8")
    old = limits.get("max_streams")
    if old == slots:
        print(f"eval baseline {name} already in sync: limits.max_streams={slots}")
    else:
        try:
            new_text = rewrite_max_streams(overlay_path, raw_text, slots)
        except RuntimeError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        try:
            with open(overlay_path, "w", encoding="utf-8", newline="") as f:
                f.write(new_text)
        except OSError as exc:
            print(f"ERROR: failed to write {overlay_path}: {exc}", file=sys.stderr)
            return 1
        print(f"synced {overlay_path}: limits.max_streams {old} -> {slots} (from parallel_slots)")

    try:
        set_active(bdir, name)
    except OSError as exc:
        print(f"ERROR: failed to write active marker in {bdir}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
