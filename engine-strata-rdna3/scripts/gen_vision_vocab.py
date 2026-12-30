#!/usr/bin/env python3
"""gen_vision_vocab.py — build a metadata-only GGUF for strata-vision from a model GGUF.

strata-vision opens the text model for its tokenizer only (llama.cpp mtmd).  The Qwen4 shard's metadata says
`tokenizer.ggml.pre = qwen4`, which llama.cpp's vocab loader does not know (it knows `qwen35`), and the file is
23 GB with weights the reader never uses.  This tool copies the key/value header of the source GGUF into a new
GGUF with no tensors and sets `tokenizer.ggml.pre` to `qwen35` (the pre-tokenizer llama.cpp implements for the
Qwen3.5/4 family, same vocabulary), leaving every other key, type and value byte-for-byte unchanged.

It reads only the header of the source file (about 11 MB for Qwen4 UD-Q4_K_M shard 1), never the weights.

Usage:
  python gen_vision_vocab.py --gguf Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
      --out qwen4-35b-a3b-vision-vocab.gguf [--pre qwen35]
"""
from __future__ import annotations

import argparse
import os
import struct
import sys
import tempfile
from pathlib import Path

GGUF_MAGIC = b"GGUF"
SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
CHUNK = 1 << 20


def _read_exact(fin, n: int) -> bytes:
    b = fin.read(n)
    if len(b) != n:
        raise ValueError("source GGUF is truncated in its header")
    return b


def _copy_exact(fin, fout, n: int) -> None:
    left = n
    while left > 0:
        chunk = fin.read(min(CHUNK, left))
        if not chunk:
            raise ValueError("source GGUF is truncated in its header")
        fout.write(chunk)
        left -= len(chunk)


def _read_u32(fin) -> int:
    return struct.unpack("<I", _read_exact(fin, 4))[0]


def _read_u64(fin) -> int:
    return struct.unpack("<Q", _read_exact(fin, 8))[0]


def _copy_string(fin, fout) -> bytes:
    """Copy one GGUF string (u64 length + bytes) verbatim; returns the bytes (for key/pre checks)."""
    n = _read_u64(fin)
    if n > (1 << 26):
        raise ValueError(f"a string in the GGUF header is too long ({n} bytes)")
    fout.write(struct.pack("<Q", n))
    if n <= (1 << 20):
        s = _read_exact(fin, n)
        fout.write(s)
        return s
    left = n
    while left > 0:
        chunk = fin.read(min(CHUNK, left))
        if not chunk:
            raise ValueError("source GGUF is truncated in its header")
        fout.write(chunk)
        left -= len(chunk)
    return b""


def _copy_value(fin, fout, vtype: int, replace_key: bytes | None, new_pre: bytes) -> bool:
    """Copy one KV value.  Returns True when tokenizer.ggml.pre was replaced."""
    if vtype == 8:  # string
        if replace_key == b"tokenizer.ggml.pre":
            n = _read_u64(fin)
            _read_exact(fin, n)
            fout.write(struct.pack("<Q", len(new_pre)))
            fout.write(new_pre)
            return True
        _copy_string(fin, fout)
        return False
    if vtype == 9:  # array
        et = _read_u32(fin)
        n = _read_u64(fin)
        fout.write(struct.pack("<IQ", et, n))
        if et == 8:
            for _ in range(n):
                _copy_string(fin, fout)
            return False
        size = SCALAR_SIZES.get(et)
        if size is None:
            raise ValueError(f"unsupported array element type {et} in GGUF header")
        _copy_exact(fin, fout, n * size)
        return False
    size = SCALAR_SIZES.get(vtype)
    if size is None:
        raise ValueError(f"unsupported GGUF value type {vtype} in header")
    b = _read_exact(fin, size)
    fout.write(b)
    return False


def build_vision_vocab(src: Path, out: Path, pre: str = "qwen35") -> dict:
    pre_bytes = pre.encode("utf-8")
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmppath = tempfile.mkstemp(prefix=out.name + ".", suffix=".part", dir=str(out.parent))
    os.close(fd)
    tmp = Path(tmppath)
    try:
        with open(src, "rb") as fin, open(tmp, "wb") as fout:
            magic = _read_exact(fin, 4)
            if magic != GGUF_MAGIC:
                raise ValueError(f"{src} is not a GGUF file (magic {magic!r})")
            version = _read_u32(fin)
            if version not in (2, 3):
                raise ValueError(f"GGUF version {version} is not supported (need 2 or 3)")
            n_tensors = _read_u64(fin)
            n_kv = _read_u64(fin)
            if n_kv > 100000:
                raise ValueError(f"too many metadata keys ({n_kv})")
            # new file: same version and metadata count, no tensors
            fout.write(GGUF_MAGIC + struct.pack("<IQQ", version, 0, n_kv))
            replaced = False
            for _ in range(n_kv):
                key = _copy_string(fin, fout)
                vtype = _read_u32(fin)
                fout.write(struct.pack("<I", vtype))
                did = _copy_value(fin, fout, vtype, key, pre_bytes)
                replaced = replaced or did
            if not replaced:
                raise ValueError("source GGUF has no string key tokenizer.ggml.pre")
            size = fout.tell()
        os.replace(tmp, out)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    return {"version": version, "source_tensors": n_tensors, "kv": n_kv, "size": size, "pre": pre}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gguf", required=True, type=Path, help="source model GGUF (read header only)")
    ap.add_argument("--out", required=True, type=Path, help="output metadata-only GGUF")
    ap.add_argument("--pre", default="qwen35", help="tokenizer.ggml.pre value for llama.cpp (default: qwen35)")
    a = ap.parse_args(argv)
    try:
        info = build_vision_vocab(a.gguf, a.out, a.pre)
    except Exception as e:  # noqa: BLE001
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(f"wrote {a.out} ({info['size']} bytes): 0 tensors, {info['kv']} metadata keys, "
          f"tokenizer.ggml.pre={info['pre']} (source had {info['source_tensors']} tensors)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
