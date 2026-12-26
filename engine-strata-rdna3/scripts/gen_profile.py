#!/usr/bin/env python3
"""gen_profile.py — 生成任意层数/专家数的均匀 STRP v1 expert profile。

为什么需要它：
  上游 tools/make_profile.py 把 N_LAYER, N_EXPERT = 48, 512 写死（Flash-Next 的几何），--n-expert 只能
  改专家数、改不了层数。Qwen4 q4_lite 是 40 层 × 256 专家 = 10,240 个 (layer, expert)，而引擎
  （src/core/expert_cache.cpp read_expert_profile）严格校验 header 的 nl/ne 与模型一致，否则拒绝启动：
      "read_expert_profile: ... is 48x512 but this model is 40x256"

格式（与 tools/make_profile.py::write_profile 完全一致，小端）：
  magic  "STRP" (4 B)
  u32    version = 1, n_layers, n_experts, slots, n_ranked
  pair[] n_ranked × (u16 layer, u16 expert)           # 排名顺序
  i32[]  n_layers × n_experts                         # table[layer][expert] = slot，未排名为 -1

排序与 make_profile.py 的 fill 一致（expert 为外层、layer 为内层，交错各层）；默认所有 pair 都排名
（slots = n_layers × n_experts），这样一张 48 GB 卡能装多少专家就装多少、不被人为截断。
"""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

MAGIC = b"STRP"
VERSION = 1


def build_profile(n_layers: int, n_experts: int, slots: int | None = None) -> bytes:
    if n_layers <= 0 or n_experts <= 0:
        raise ValueError("layers and experts must be positive")
    total = n_layers * n_experts
    if slots is None or slots <= 0:
        slots = total
    if slots > total:
        raise ValueError(f"slots {slots} exceeds layers*experts {total}")
    if n_layers > 65535 or n_experts > 65535:
        raise ValueError("layer/expert id must fit in u16")
    ranked = [(layer, e) for e in range(n_experts) for layer in range(n_layers)][:slots]
    table = [[-1] * n_experts for _ in range(n_layers)]
    for slot, (layer, e) in enumerate(ranked):
        table[layer][e] = slot
    blob = bytearray()
    blob += MAGIC + struct.pack("<5I", VERSION, n_layers, n_experts, slots, len(ranked))
    for layer, e in ranked:
        blob += struct.pack("<HH", layer, e)
    for layer in range(n_layers):
        blob += struct.pack("<%di" % n_experts, *table[layer])
    return bytes(blob)


def validate_profile(blob: bytes, n_layers: int, n_experts: int) -> tuple[int, int]:
    """按引擎的规则校验；返回 (slots, n_ranked)。"""
    if len(blob) < 24 or blob[:4] != MAGIC:
        raise ValueError("not a STRP profile")
    version, nl, ne, slots, n_ranked = struct.unpack_from("<5I", blob, 4)
    if version != VERSION:
        raise ValueError(f"version {version} != {VERSION}")
    if (nl, ne) != (n_layers, n_experts):
        raise ValueError(f"{nl}x{ne} != {n_layers}x{n_experts}")
    if n_ranked > slots:
        raise ValueError("n_ranked > slots")
    want_len = 24 + 4 * n_ranked + 4 * nl * ne
    if len(blob) != want_len:
        raise ValueError(f"size {len(blob)} != {want_len}")
    for i in range(n_ranked):
        layer, e = struct.unpack_from("<HH", blob, 24 + 4 * i)
        if layer >= n_layers or e >= n_experts:
            raise ValueError(f"pair {i} out of range: ({layer}, {e})")
    return slots, n_ranked


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layers", type=int, required=True, help="number of MoE layers (Qwen4 q4_lite: 40)")
    ap.add_argument("--experts", type=int, required=True, help="routed experts per layer (Qwen4 q4_lite: 256)")
    ap.add_argument("--slots", type=int, default=0, help="ranked slots (default 0 = layers*experts, rank every pair)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    blob = build_profile(a.layers, a.experts, a.slots or None)
    validate_profile(blob, a.layers, a.experts)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_bytes(blob)
    tmp.replace(out)
    slots, n_ranked = validate_profile(out.read_bytes(), a.layers, a.experts)
    print(f"wrote {out}: STRP v1 {a.layers}x{a.experts}, slots={slots}, ranked={n_ranked}, {len(blob)} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
