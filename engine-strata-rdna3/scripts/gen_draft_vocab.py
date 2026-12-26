#!/usr/bin/env python3
"""gen_draft_vocab.py — 生成引擎 --mtp-draft-vocab 用的 draft_vocab_full.bin（全词表恒等映射）。

背景（docs/rdna3/QWEN4.md）：
  "draft_vocab_full.bin = the identity map of all 248,320 token ids (int32)"。
  草稿头只对词表子集算 logits；全词表恒等映射 int32 little-endian 即 [0, 1, 2, ..., n-1]。
  440257 实测用的就是它；仓库自带的 rdna3/draft_vocab_zh60k.bin 截断到 60k 会让 decode 掉约 10.7%，不要用。

词表大小从 tokenizer/ 目录的 vocab.json 读取（由 tools/strata_tokenizer.py 从 GGUF 生成，Qwen4 为 248320）。

用法：
  python3 gen_draft_vocab.py --tokenizer <model>/pack-trunk40/tokenizer --out <model>/dflash2-pack/draft_vocab_full.bin
"""
from __future__ import annotations

import argparse
import json
import sys
from array import array
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", required=True, help="tokenizer dir containing vocab.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect", type=int, default=0, help="optional expected vocab size (e.g. 248320); 0 = no check")
    a = ap.parse_args()
    vocab = json.loads((Path(a.tokenizer) / "vocab.json").read_text(encoding="utf-8"))
    n = len(vocab)
    if n <= 0:
        raise SystemExit(f"empty vocab in {a.tokenizer}")
    if a.expect and n != a.expect:
        raise SystemExit(f"vocab size {n} != expected {a.expect}")
    ids = array("i", range(n))
    if ids.itemsize != 4:
        raise SystemExit(f"array('i') is {ids.itemsize} bytes on this platform, need 4")
    if sys.byteorder != "little":
        ids.byteswap()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_bytes(ids.tobytes())
    tmp.replace(out)
    print(f"wrote {out}: {n} int32 ids ({out.stat().st_size} bytes), identity map")
    return 0


if __name__ == "__main__":
    sys.exit(main())
