#!/usr/bin/env python3
"""test-tools.py — 本地单元测试（不联网、不连远端）：
  * gen_profile.py      STRP v1 40×256 均匀 profile 的格式/字节长度/排序/截断/校验
  * gen_draft_vocab.py  全词表恒等映射 int32
  * gen_vision_vocab.py 只读 GGUF 头生成 0 张量视觉词表（pre=qwen35，其余 KV 字节不变）
  * config/*.json       运行配置模板的占位符、JSON 合法性、关键参数（batch+vision / 单流两种渲染）
  * config/strata.conf  关键常量与校验值格式
"""
from __future__ import annotations

import importlib.util
import json
import re
import struct
import subprocess
import sys
import tempfile
from array import array
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FAILED = 0


def check(ok: bool, msg: str) -> None:
    global FAILED
    if ok:
        print(f"  PASS  {msg}")
    else:
        print(f"  FAIL  {msg}")
        FAILED += 1


def load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_profile() -> None:
    print("== gen_profile.py ==")
    gp = load_mod("gen_profile", HERE / "gen_profile.py")
    L, E = 40, 256
    blob = gp.build_profile(L, E)
    expect_len = 24 + 8 * L * E
    check(len(blob) == expect_len, f"40x256 full profile size {len(blob)} == {expect_len}")
    check(blob[:4] == b"STRP", "magic STRP")
    ver, nl, ne, slots, n_ranked = struct.unpack_from("<5I", blob, 4)
    check((ver, nl, ne, slots, n_ranked) == (1, L, E, L * E, L * E), f"header v1 {L}x{E} slots={slots} ranked={n_ranked}")
    pairs = [struct.unpack_from("<HH", blob, 24 + 4 * i) for i in range(n_ranked)]
    check(len(pairs) == L * E and len(set(pairs)) == L * E, "all 10240 pairs unique")
    check(pairs[0] == (0, 0) and pairs[1] == (1, 0) and pairs[L] == (0, 1), "fill order is expert-major/layer-minor (matches make_profile.py)")
    table = struct.unpack_from("<%di" % (L * E), blob, 24 + 4 * n_ranked)
    check(min(table) == 0 and max(table) == L * E - 1 and len(set(table)) == L * E, "table maps every pair to its slot")
    check(table[0] == 0 and table[1] == L and table[E] == 1, "table[layer][expert] == slot")
    check(gp.validate_profile(blob, L, E) == (L * E, L * E), "validate_profile accepts 40x256")
    # wrong dims rejected (the exact engine failure mode: 48x512 vs 40x256)
    try:
        gp.validate_profile(blob, 48, 512)
        check(False, "48x512 profile must be rejected for 40x256 model")
    except ValueError as e:
        check("48x512" in str(e) or "!= 48x512" in str(e), f"wrong dims rejected: {e}")

    trunc = gp.build_profile(L, E, 100)
    v2 = gp.validate_profile(trunc, L, E)
    check(v2 == (100, 100), "truncated profile slots=100 ranked=100")
    t2 = struct.unpack_from("<%di" % (L * E), trunc, 24 + 400)
    check(sum(1 for x in t2 if x == -1) == L * E - 100, "truncated table has -1 for unranked pairs")

    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "expert-profile.bin"
        rc = subprocess.run([sys.executable, str(HERE / "gen_profile.py"), "--layers", "40", "--experts", "256",
                             "--out", str(out)], capture_output=True, text=True)
        check(rc.returncode == 0 and out.is_file() and out.stat().st_size == expect_len, f"CLI wrote {expect_len} bytes")
        check(not (Path(td) / "expert-profile.bin.tmp").exists(), "no .tmp left behind")
        bad = subprocess.run([sys.executable, str(HERE / "gen_profile.py"), "--layers", "40", "--experts", "256",
                              "--slots", "99999", "--out", str(Path(td) / "bad.bin")], capture_output=True, text=True)
        check(bad.returncode != 0, "slots > layers*experts rejected by CLI")


def test_draft_vocab() -> None:
    print("== gen_draft_vocab.py ==")
    with tempfile.TemporaryDirectory() as td:
        tok = Path(td) / "tokenizer"
        tok.mkdir()
        n = 12345
        vocab = {f"tok{i}": i for i in range(n)}
        (tok / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
        out = Path(td) / "draft_vocab_full.bin"
        rc = subprocess.run([sys.executable, str(HERE / "gen_draft_vocab.py"), "--tokenizer", str(tok),
                             "--out", str(out), "--expect", str(n)], capture_output=True, text=True)
        check(rc.returncode == 0 and out.stat().st_size == 4 * n, "identity file size = 4 * vocab_size")
        ids = array("i")
        ids.frombytes(out.read_bytes())
        if sys.byteorder != "little":
            ids.byteswap()
        check(list(ids) == list(range(n)), "content is identity map [0..n-1] int32 LE")
        bad = subprocess.run([sys.executable, str(HERE / "gen_draft_vocab.py"), "--tokenizer", str(tok),
                              "--out", str(Path(td) / "bad.bin"), "--expect", str(n + 1)], capture_output=True, text=True)
        check(bad.returncode != 0, "--expect mismatch rejected")


def test_vision_vocab() -> None:
    print("== gen_vision_vocab.py ==")
    pre_key = struct.pack("<Q", len(b"tokenizer.ggml.pre")) + b"tokenizer.ggml.pre"

    def kv_str(key: bytes, value: bytes) -> bytes:
        return struct.pack("<Q", len(key)) + key + struct.pack("<I", 8) + struct.pack("<Q", len(value)) + value

    def kv_scalar(key: bytes, vtype: int, fmt: str, value) -> bytes:
        return struct.pack("<Q", len(key)) + key + struct.pack("<I", vtype) + struct.pack(fmt, value)

    def kv_arr_str(key: bytes, items: list[bytes]) -> bytes:
        body = struct.pack("<IQ", 8, len(items)) + b"".join(struct.pack("<Q", len(x)) + x for x in items)
        return struct.pack("<Q", len(key)) + key + struct.pack("<I", 9) + body

    def kv_arr_u32(key: bytes, items: list[int]) -> bytes:
        body = struct.pack("<IQ", 4, len(items)) + b"".join(struct.pack("<I", x) for x in items)
        return struct.pack("<Q", len(key)) + key + struct.pack("<I", 9) + body

    entries = [
        kv_str(b"general.name", b"qwen4-test"),
        kv_str(b"tokenizer.ggml.pre", b"qwen4"),
        kv_arr_str(b"tokenizer.ggml.tokens", [b"a", b"bb", b"ccc"]),
        kv_arr_u32(b"qwen4.layers", [40, 256]),
        kv_scalar(b"qwen4.split.count", 4, "<I", 2),
        kv_scalar(b"qwen4.scale", 6, "<f", 0.5),
        kv_scalar(b"qwen4.flag", 7, "<B", 1),
    ]
    src_bytes = b"GGUF" + struct.pack("<IQQ", 3, 911, len(entries)) + b"".join(entries)
    expected_entries = []
    for e in entries:
        if e.startswith(pre_key):
            expected_entries.append(pre_key + struct.pack("<I", 8) + struct.pack("<Q", 6) + b"qwen35")
        else:
            expected_entries.append(e)
    expected = b"GGUF" + struct.pack("<IQQ", 3, 0, len(entries)) + b"".join(expected_entries)

    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "shard1.gguf"
        out = Path(td) / "vision-vocab.gguf"
        src.write_bytes(src_bytes)
        rc = subprocess.run([sys.executable, str(HERE / "gen_vision_vocab.py"),
                             "--gguf", str(src), "--out", str(out)], capture_output=True, text=True)
        check(rc.returncode == 0 and out.is_file(), f"CLI wrote output ({rc.stdout.strip() or rc.stderr.strip()})")
        check(out.read_bytes() == expected,
              "output = source metadata with 0 tensors, tokenizer.ggml.pre=qwen35, all other KV bytes identical")
        check(out.stat().st_size == len(src_bytes) + 1, "output is 1 byte longer (qwen4 -> qwen35)")
        leftovers = [p.name for p in Path(td).iterdir() if p.name.endswith(".part")]
        check(not leftovers, "no .part file left behind")
        out2 = Path(td) / "custom.gguf"
        rc2 = subprocess.run([sys.executable, str(HERE / "gen_vision_vocab.py"),
                              "--gguf", str(src), "--out", str(out2), "--pre", "qwen3"], capture_output=True, text=True)
        check(rc2.returncode == 0 and b"qwen3" in out2.read_bytes(), "--pre override accepted")
        nob = [e for e in entries if not e.startswith(pre_key)]
        src2 = Path(td) / "nopre.gguf"
        src2.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 1, len(nob)) + b"".join(nob))
        bad_out = Path(td) / "bad.gguf"
        rc3 = subprocess.run([sys.executable, str(HERE / "gen_vision_vocab.py"),
                              "--gguf", str(src2), "--out", str(bad_out)], capture_output=True, text=True)
        check(rc3.returncode != 0, "source without tokenizer.ggml.pre rejected")
        check(not bad_out.exists(), "no output written on failure")


def test_templates() -> None:
    print("== config/run-*.json templates ==")
    base = {
        "@ROCM@": "/home/u/ubuntu-amd-ai-setup/rocm-10.2.0",
        "@MODEL@": "/home/u/ubuntu-amd-ai-setup/engine-strata-rdna3/models/qwen4-35b-a3b",
        "@DOWNLOADS@": "/home/u/ubuntu-amd-ai-setup/engine-strata-rdna3/downloads",
        "@EXE@": "/home/u/ubuntu-amd-ai-setup/engine-strata-rdna3/src/Strata-rdna3/build-q4lite/strata",
        "@PLE_IO@": "ram",
        "@EXPERT_CACHE@": "auto",
        "@PREFILL_CHUNK@": "8192",
        "@MAX_CONTEXT@": "524288",
        "@KV_TYPE@": "int8",
        "@VRAM_RESERVE_MIB@": "512",
        "@CONV_CACHE_MIB@": "8192",
        "@ENGINE_SILENCE_S@": "600",
        "@MODEL_NAME@": "qwen4-35b-a3b",
        "@ARCH@": "qwen4exp",
        "@LOG_FILE@": "/home/u/ubuntu-amd-ai-setup/engine-strata-rdna3/logs/engine.log",
    }
    modes = {
        "batch+vision": {
            "@EXTRA_ARGS@": ',\n  "--batch",\n  "4",\n  "--batch-context",\n  "524288",\n  "--vision"',
            "@EXTRA_ENV@": ',\n  "GPU_MAX_HW_QUEUES": "6",\n  "STRATA_KV_POOL_CELLS": "1585152"',
            "@VISION_FIELD@": ',\n "vision": {\n  "exe": "/home/u/ubuntu-amd-ai-setup/engine-strata-rdna3/bin/strata-vision",'
                              '\n  "mmproj": "/home/u/ubuntu-amd-ai-setup/engine-strata-rdna3/models/qwen4-35b-a3b/mmproj-Qwen4-35B-A3B-Q8_0.gguf",'
                              '\n  "model": "/home/u/ubuntu-amd-ai-setup/engine-strata-rdna3/models/qwen4-35b-a3b/qwen4-35b-a3b-vision-vocab.gguf",'
                              '\n  "gpu": false,\n  "max_tokens": 1024,\n  "threads": 16\n }',
        },
        "single-stream": {
            "@EXTRA_ARGS@": ',\n  "--conversation-cache-slots",\n  "4",\n  "--prompt-cache",\n  "6"',
            "@EXTRA_ENV@": "",
            "@VISION_FIELD@": "",
        },
    }
    for name, drafting in (("run-qwen4-q4km-dflash2.json", True), ("run-qwen4-q4km-nospec.json", False)):
        raw = (ROOT / "config" / name).read_text(encoding="utf-8")
        for tok in base:
            check(tok in raw, f"{name}: contains placeholder {tok}")
        for tok in ("@EXTRA_ARGS@", "@EXTRA_ENV@", "@VISION_FIELD@"):
            check(tok in raw, f"{name}: contains marker {tok}")
        for mode, extra in modes.items():
            s = raw
            for k, v in {**base, **extra}.items():
                s = s.replace(k, v)
            tag = f"{name} [{mode}]"
            check(not re.search(r"@[A-Z_]+@", s), f"{tag}: no unreplaced placeholders after render")
            try:
                cfg = json.loads(s)
                ok_json = True
            except Exception as e:  # noqa: BLE001
                ok_json = False
                cfg = {}
                print(f"    JSON error: {e}")
            check(ok_json, f"{tag}: renders to valid JSON")
            args = cfg.get("args", [])
            for flag in ("--pack", "--native", "--native-dense-gguf", "--ple-gguf", "--ple-io", "--expert-profile",
                         "--expert-cache", "--prefill", "--max-context", "--kv", "--kv-grow", "--vram-reserve-mib",
                         "--conversation-cache-mib", "--mtp-draft-vocab"):
                check(flag in args, f"{tag}: args has {flag}")
            def argval(flag: str):
                return args[args.index(flag) + 1] if flag in args and args.index(flag) + 1 < len(args) else None
            check(argval("--max-context") == "524288", f"{tag}: --max-context 524288")
            check(argval("--conversation-cache-mib") == "8192", f"{tag}: --conversation-cache-mib 8192")
            check(argval("--kv") == "int8" and "--kv-grow" in args, f"{tag}: --kv int8 --kv-grow")
            check(cfg.get("model_name") == "qwen4-35b-a3b" and cfg.get("backend") == "hip", f"{tag}: model_name/backend")
            check(cfg.get("env", {}).get("STRATA_HIP_WMMA") == "1" and cfg.get("env", {}).get("STRATA_NO_ARENA_THP") == "1",
                  f"{tag}: rdna3 env switches")
            check(cfg.get("log") == base["@LOG_FILE@"], f"{tag}: log path")
            check("tokenizer" in cfg and cfg["tokenizer"].endswith("/pack-trunk40/tokenizer"), f"{tag}: tokenizer path")
            if mode == "batch+vision":
                check(argval("--batch") == "4" and argval("--batch-context") == "524288", f"{tag}: --batch 4 --batch-context 524288")
                check("--vision" in args, f"{tag}: --vision in args")
                check("--conversation-cache-slots" not in args and "--prompt-cache" not in args,
                      f"{tag}: does not pin cache slots/prompt-cache (engine default 64 / 6 in batch mode)")
                check(cfg.get("env", {}).get("GPU_MAX_HW_QUEUES") == "6"
                      and cfg.get("env", {}).get("STRATA_KV_POOL_CELLS") == "1585152", f"{tag}: extra env keys")
                v = cfg.get("vision", {})
                check(v.get("gpu") is False and v.get("exe", "").endswith("/bin/strata-vision"), f"{tag}: vision cpu reader")
                check(v.get("mmproj", "").endswith("/mmproj-Qwen4-35B-A3B-Q8_0.gguf")
                      and v.get("model", "").endswith("/qwen4-35b-a3b-vision-vocab.gguf"), f"{tag}: vision weights")
                check(v.get("max_tokens") == 1024 and v.get("threads") == 16, f"{tag}: vision limits")
            else:
                check(argval("--conversation-cache-slots") == "4" and argval("--prompt-cache") == "6",
                      f"{tag}: pins --conversation-cache-slots 4 --prompt-cache 6")
                check("--batch" not in args and "--vision" not in args, f"{tag}: no --batch/--vision")
                check("vision" not in cfg, f"{tag}: no vision section")
                check(set(cfg.get("env", {})) == {"STRATA_HIP_WMMA", "STRATA_SELECT_WMMA", "STRATA_NO_ARENA_THP"},
                      f"{tag}: no extra env keys")
            if drafting:
                check(cfg.get("drafting") == "dflash2", f"{tag}: drafting=dflash2")
                check(cfg.get("dflash2", {}).get("family") == "qwen4" and cfg.get("dflash2", {}).get("tap") == "block-input",
                      f"{tag}: dflash2 family=qwen4 tap=block-input")
                check(cfg.get("dflash2", {}).get("pack", "").endswith("qwen4-35b-a3b-dflash2-q8_0.pack"),
                      f"{tag}: dflash2 pack path")
                check(cfg.get("user_args") == ["--spec", "8", "--draft-conf", "0.35"], f"{tag}: user_args spec 8 / conf 0.35")
            else:
                check("drafting" not in cfg and "dflash2" not in cfg, f"{tag}: no drafter keys")
                check(cfg.get("user_args") == ["--spec", "2"], f"{tag}: user_args --spec 2 (prompt-lookup only)")


def read_conf(path: Path) -> dict:
    conf = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#") or "=" not in ln:
            continue
        k, v = ln.split("=", 1)
        conf[k.strip()] = v.strip()
    return conf


def test_conf() -> None:
    print("== config/strata.conf ==")
    conf = read_conf(ROOT / "config" / "strata.conf")
    for k in ("gguf_shard1_sha256", "gguf_shard2_sha256", "dflash_model_sha256"):
        check(bool(re.fullmatch(r"[0-9a-f]{64}", conf.get(k, ""))), f"{k} is 64-hex sha256")
    check(conf.get("gguf_shard1_sha256", "").startswith("d37d1909"), "shard1 sha matches hf-mirror LFS oid")
    check(conf.get("gguf_shard2_sha256", "").startswith("419b9385"), "shard2 sha matches hf-mirror LFS oid")
    check(conf.get("dflash_model_sha256", "").startswith("50dd263e"), "dflash2 sha matches hf-mirror LFS oid")
    check(conf.get("dflash_config_size") == "2072", "dflash config size 2072")
    check(conf.get("port") == "8081" and conf.get("port") != "8080", "service port 8081 (not Avalon's 8080)")
    check(conf.get("max_context") == "524288", "max_context 524288 (2026-12-29 4 slot x 512K production default)")
    check(conf.get("batch_slots") == "4" and conf.get("batch_context") == "524288", "batch 4 slots x 512K")
    check(conf.get("run_profile") == "dflash2", "run_profile dflash2 (default entry)")
    check(conf.get("conversation_cache_mib") == "8192" and conf.get("prompt_cache") == "6",
          "conversation cache on: 8 GiB budget / 6 checkpoints (prompt_cache not passed in batch mode)")
    check(conf.get("conversation_cache_slots") == "4", "conversation_cache_slots 4 (single-stream fallback only)")
    check(conf.get("gpu_max_hw_queues") == "6", "GPU_MAX_HW_QUEUES 6")
    check(conf.get("conversation_ssd") == ".cache/strata" and conf.get("conversation_ssd_mib") == "16384",
          "conversation SSD spill ~/.cache/strata capped at 16 GiB")
    check(conf.get("kv_pool") == "1" and conf.get("kv_views") == "1"
          and conf.get("kv_pool_cells") == "1585152" and conf.get("kv_pool_host_cells") == "532480"
          and conf.get("batch_share") == "0", "shared KV pool (1585152 / host 532480 cells, batch share off)")
    check(conf.get("vision_mode") == "cpu" and conf.get("vision_build_dir") == "build-vision"
          and conf.get("vision_portable") == "0", "vision: CPU reader built from tools/vision (native, not portable)")
    check(conf.get("vision_mmproj") == "mmproj-Qwen4-35B-A3B-Q8_0.gguf"
          and bool(re.fullmatch(r"[0-9a-f]{64}", conf.get("vision_mmproj_sha256", "")))
          and conf.get("vision_mmproj_sha256", "").startswith("a9a7a9f7")
          and conf.get("vision_mmproj_size") == "614194208", "vision mmproj: ggml-org Q8_0 (614194208 B, sha a9a7a9f7...)")
    check(conf.get("vision_vocab") == "qwen4-35b-a3b-vision-vocab.gguf" and conf.get("vision_vocab_pre") == "qwen35",
          "vision vocab metadata GGUF with pre=qwen35")
    check(conf.get("vision_threads") == "16" and conf.get("vision_max_tokens") == "1024", "vision threads 16 / max_tokens 1024")
    check(conf.get("bench_lengths") == "2048,4096,16384,32768,131072",
          "bench lengths 2K/4K/16K/32K/128K (eval single parity)")
    check(conf.get("qwen4_layers") == "40" and conf.get("qwen4_experts") == "256", "profile dims 40x256")
    check(conf.get("geometry") == "q4_lite" and conf.get("build_dir") == "build-q4lite", "q4_lite geometry build")
    check(conf.get("dflash_pack") == "qwen4-35b-a3b-dflash2-q8_0.pack", "dflash2 pack name")
    check(conf.get("rocm_prefix") == "ubuntu-amd-ai-setup/rocm-10.2.0", "reuses parent ROCm prefix read-only")
    check(conf.get("strata_commit") == "4d3b7d1a", "Strata commit pinned to 2026-12-30 main (4d3b7d1a)")
    check("strata_local_repo" in conf and conf.get("strata_local_repo") == ""
          and conf.get("strata_local_ref") == "main",
          "local repo key present (empty = codeload tarball fallback), ref main")
    check(conf.get("strata_src_tar") == "Strata-rdna3-4d3b7d1a.tar.gz", "fallback tarball name matches 4d3b7d1a")
    # 依赖检查：lib.sh 的 REQUIRED_KEYS 必须都在 strata.conf 里
    lib = (HERE / "lib.sh").read_text(encoding="utf-8")
    m = re.search(r"REQUIRED_KEYS=\((.*?)\)", lib, re.S)
    keys = m.group(1).split() if m else []
    missing = [k for k in keys if k not in conf or not conf[k]]
    check(bool(keys) and not missing, f"all {len(keys)} REQUIRED_KEYS present in strata.conf" + (f" (missing: {missing})" if missing else ""))


def test_profiles() -> None:
    print("== config/profiles/*.conf ==")
    pdir = ROOT / "config" / "profiles"
    expected = {
        "prod-dflash2-128k": {"run_profile": "dflash2", "max_context": "131072",
                              "conversation_cache_mib": "0", "conversation_cache_slots": "4", "prompt_cache": "0"},
        "prod-dflash2-132k-cache16g": {"run_profile": "dflash2", "max_context": "135168",
                                       "conversation_cache_mib": "16384", "conversation_cache_slots": "4",
                                       "prompt_cache": "6"},
        "prod-dflash2-132k-cache8g": {"run_profile": "dflash2", "max_context": "135168",
                                      "conversation_cache_mib": "8192", "conversation_cache_slots": "2",
                                      "prompt_cache": "6"},
        "baseline-nospec-128k": {"run_profile": "nospec", "max_context": "131072",
                                 "conversation_cache_mib": "0", "conversation_cache_slots": "4", "prompt_cache": "0"},
        "prod-dflash2-256k": {"run_profile": "dflash2", "max_context": "262144",
                              "conversation_cache_mib": "8192", "conversation_cache_slots": "1", "prompt_cache": "6"},
        "prod-dflash2-4slot-512k": {"run_profile": "dflash2", "max_context": "524288",
                                    "conversation_cache_mib": "8192", "conversation_cache_slots": "4",
                                    "prompt_cache": "6"},
    }
    lib = (HERE / "lib.sh").read_text(encoding="utf-8")
    m = re.search(r"REQUIRED_KEYS=\((.*?)\)", lib, re.S)
    keys = m.group(1).split() if m else []
    confs = {}
    for name, exp in expected.items():
        p = pdir / f"{name}.conf"
        check(p.is_file(), f"profile file {name}.conf exists")
        if not p.is_file():
            continue
        conf = read_conf(p)
        confs[name] = conf
        missing = [k for k in keys if not conf.get(k)]
        check(bool(keys) and not missing, f"{name}: all {len(keys)} REQUIRED_KEYS present"
              + (f" (missing: {missing})" if missing else ""))
        for k in ("run_profile", "max_context", "conversation_cache_mib",
                  "conversation_cache_slots", "prompt_cache"):
            check(conf.get(k) == exp[k], f"{name}: {k}={exp[k]}")
        check(conf.get("port") == "8081" and conf.get("kv_type") == "int8", f"{name}: port 8081 / kv int8")
    if all(n in confs for n in ("prod-dflash2-128k", "baseline-nospec-128k")):
        c1, c2 = confs["prod-dflash2-128k"], confs["baseline-nospec-128k"]
        diff = sorted(k for k in set(c1) | set(c2) if c1.get(k) != c2.get(k))
        check(diff == ["run_profile"], f"128K pair differs only in run_profile (diff={diff})")
    if all(n in confs for n in ("prod-dflash2-128k", "prod-dflash2-256k")):
        c128, c256 = confs["prod-dflash2-128k"], confs["prod-dflash2-256k"]
        allowed = {"max_context", "conversation_cache_mib", "conversation_cache_slots", "prompt_cache"}
        diff = sorted(k for k in set(c128) | set(c256) if c128.get(k) != c256.get(k))
        check(set(diff) == allowed, f"prod 256k differs from 128k only in expected knobs (diff={diff})")
    if "prod-dflash2-256k" in confs:
        c = confs["prod-dflash2-256k"]
        check(int(c.get("prompt_cache", "0")) > 0 and int(c.get("conversation_cache_slots", "0")) > 0
              and int(c.get("conversation_cache_mib", "0")) > 0,
              "prod-dflash2-256k: conversation cache enabled (interlock satisfied)")
    if all(n in confs for n in ("prod-dflash2-128k", "prod-dflash2-132k-cache16g")):
        c128, c16g = confs["prod-dflash2-128k"], confs["prod-dflash2-132k-cache16g"]
        allowed = {"max_context", "conversation_cache_mib", "prompt_cache", "bench_lengths"}
        diff = sorted(k for k in set(c128) | set(c16g) if c128.get(k) != c16g.get(k))
        check(set(diff) == allowed, f"132k-cache16g differs from 128k only in expected knobs (diff={diff})")
        check(int(c16g.get("prompt_cache", "0")) > 0 and int(c16g.get("conversation_cache_mib", "0")) > 0,
              "prod-dflash2-132k-cache16g: conversation cache enabled (interlock satisfied)")
    if all(n in confs for n in ("prod-dflash2-128k", "prod-dflash2-132k-cache8g")):
        c128, c8g = confs["prod-dflash2-128k"], confs["prod-dflash2-132k-cache8g"]
        allowed = {"max_context", "conversation_cache_mib", "conversation_cache_slots",
                   "prompt_cache", "bench_lengths"}
        diff = sorted(k for k in set(c128) | set(c8g) if c128.get(k) != c8g.get(k))
        check(set(diff) == allowed, f"132k-cache8g differs from 128k only in expected knobs (diff={diff})")
        check(int(c8g.get("prompt_cache", "0")) > 0 and int(c8g.get("conversation_cache_mib", "0")) > 0
              and int(c8g.get("conversation_cache_slots", "0")) > 0,
              "prod-dflash2-132k-cache8g: conversation cache enabled (interlock satisfied)")
        # 预算必须装得下所有 slot（132K 单会话 ≈ 2.7 GiB），否则只会反复驱逐
        check(int(c8g["conversation_cache_mib"]) >= 2700 * int(c8g["conversation_cache_slots"]),
              "132k-cache8g: 8 GiB budget covers its 2 conversation slots")
    if "prod-dflash2-4slot-512k" in confs:
        c = confs["prod-dflash2-4slot-512k"]
        check(c.get("batch_slots") == "4" and c.get("batch_context") == "524288", "4slot-512k: batch 4 x 512K")
        check(c.get("vision_mode") == "cpu" and c.get("vision_mmproj") == "mmproj-Qwen4-35B-A3B-Q8_0.gguf"
              and c.get("vision_vocab") == "qwen4-35b-a3b-vision-vocab.gguf",
              "4slot-512k: vision cpu + mmproj + vision vocab")
        check(c.get("gpu_max_hw_queues") == "6" and c.get("kv_pool_cells") == "1585152"
              and c.get("kv_pool_host_cells") == "532480", "4slot-512k: KV pool cells + 6 HW queues")
        check(c.get("conversation_ssd") == ".cache/strata" and c.get("conversation_ssd_mib") == "16384",
              "4slot-512k: conversation SSD spill 16 GiB")
        check(c.get("strata_local_repo") == "" and c.get("strata_local_ref") == "main",
              "4slot-512k: local repo keys present (empty = tarball fallback)")


def main() -> int:
    test_profile()
    test_draft_vocab()
    test_vision_vocab()
    test_templates()
    test_conf()
    test_profiles()
    print()
    if FAILED == 0:
        print("ALL PASS")
        return 0
    print(f"FAILED: {FAILED} assertions")
    return 1


if __name__ == "__main__":
    sys.exit(main())
