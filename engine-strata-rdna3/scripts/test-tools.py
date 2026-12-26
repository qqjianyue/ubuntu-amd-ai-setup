#!/usr/bin/env python3
"""test-tools.py — 本地单元测试（不联网、不连远端）：
  * gen_profile.py      STRP v1 40×256 均匀 profile 的格式/字节长度/排序/截断/校验
  * gen_draft_vocab.py  全词表恒等映射 int32
  * config/*.json       运行配置模板的占位符、JSON 合法性、关键参数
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


def test_templates() -> None:
    print("== config/run-*.json templates ==")
    repl = {
        "@ROCM@": "/home/u/ubuntu-amd-ai-setup/rocm-10.2.0",
        "@MODEL@": "/home/u/ubuntu-amd-ai-setup/engine-strata-rdna3/models/qwen4-35b-a3b",
        "@DOWNLOADS@": "/home/u/ubuntu-amd-ai-setup/engine-strata-rdna3/downloads",
        "@EXE@": "/home/u/ubuntu-amd-ai-setup/engine-strata-rdna3/src/Strata-rdna3/build-q4lite/strata",
        "@PLE_IO@": "ram",
        "@EXPERT_CACHE@": "auto",
        "@PREFILL_CHUNK@": "8192",
        "@MAX_CONTEXT@": "131072",
        "@KV_TYPE@": "int8",
        "@VRAM_RESERVE_MIB@": "512",
        "@CONV_CACHE_MIB@": "0",
        "@CONV_CACHE_SLOTS@": "4",
        "@PROMPT_CACHE@": "0",
        "@ENGINE_SILENCE_S@": "600",
        "@MODEL_NAME@": "qwen4-35b-a3b",
        "@ARCH@": "qwen4exp",
    }
    for name, drafting in (("run-qwen4-q4km-dflash2.json", True), ("run-qwen4-q4km-nospec.json", False)):
        raw = (ROOT / "config" / name).read_text(encoding="utf-8")
        for tok in repl:
            check(tok in raw, f"{name}: contains placeholder {tok}")
        s = raw
        for k, v in repl.items():
            s = s.replace(k, v)
        check(not re.search(r"@[A-Z_]+@", s), f"{name}: no unreplaced placeholders after render")
        try:
            cfg = json.loads(s)
            ok_json = True
        except Exception as e:  # noqa: BLE001
            ok_json = False
            cfg = {}
            print(f"    JSON error: {e}")
        check(ok_json, f"{name}: renders to valid JSON")
        args = cfg.get("args", [])
        for flag in ("--pack", "--native", "--native-dense-gguf", "--ple-gguf", "--ple-io", "--expert-profile",
                     "--expert-cache", "--prefill", "--max-context", "--kv", "--kv-grow", "--vram-reserve-mib",
                     "--conversation-cache-mib", "--conversation-cache-slots", "--prompt-cache", "--mtp-draft-vocab"):
            check(flag in args, f"{name}: args has {flag}")
        def argval(flag: str):
            return args[args.index(flag) + 1] if flag in args and args.index(flag) + 1 < len(args) else None
        check(argval("--max-context") == "131072", f"{name}: --max-context 131072")
        check(argval("--conversation-cache-mib") == "0" and argval("--prompt-cache") == "0", f"{name}: caches disabled")
        check(argval("--conversation-cache-slots") == "4", f"{name}: --conversation-cache-slots 4 (engine default, pinned)")
        check(argval("--kv") == "int8" and "--kv-grow" in args, f"{name}: --kv int8 --kv-grow")
        check(cfg.get("model_name") == "qwen4-35b-a3b" and cfg.get("backend") == "hip", f"{name}: model_name/backend")
        check(cfg.get("env", {}).get("STRATA_HIP_WMMA") == "1" and cfg.get("env", {}).get("STRATA_NO_ARENA_THP") == "1",
              f"{name}: rdna3 env switches")
        check("tokenizer" in cfg and cfg["tokenizer"].endswith("/pack-trunk40/tokenizer"), f"{name}: tokenizer path")
        if drafting:
            check(cfg.get("drafting") == "dflash2", f"{name}: drafting=dflash2")
            check(cfg.get("dflash2", {}).get("family") == "qwen4" and cfg.get("dflash2", {}).get("tap") == "block-input",
                  f"{name}: dflash2 family=qwen4 tap=block-input")
            check(cfg.get("dflash2", {}).get("pack", "").endswith("qwen4-35b-a3b-dflash2-q8_0.pack"), f"{name}: dflash2 pack path")
            check(cfg.get("user_args") == ["--spec", "8", "--draft-conf", "0.35"], f"{name}: user_args spec 8 / conf 0.35")
        else:
            check("drafting" not in cfg and "dflash2" not in cfg, f"{name}: no drafter keys")
            check(cfg.get("user_args") == ["--spec", "2"], f"{name}: user_args --spec 2 (prompt-lookup only)")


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
    check(conf.get("max_context") == "135168", "max_context 135168 (132K: 128K case + npredict headroom)")
    check(conf.get("run_profile") == "dflash2", "run_profile dflash2 (default entry)")
    check(conf.get("conversation_cache_mib") == "8192" and conf.get("prompt_cache") == "6",
          "conversation cache on: 8 GiB budget + 6 checkpoints (2026-12-26 RAM-first default)")
    check(conf.get("conversation_cache_slots") == "2", "conversation_cache_slots 2 (2 x ~2.7 GiB fits 8 GiB)")
    check(conf.get("bench_lengths") == "2048,4096,16384,32768,131072",
          "bench lengths 2K/4K/16K/32K/128K (eval single parity)")
    check(conf.get("qwen4_layers") == "40" and conf.get("qwen4_experts") == "256", "profile dims 40x256")
    check(conf.get("geometry") == "q4_lite" and conf.get("build_dir") == "build-q4lite", "q4_lite geometry build")
    check(conf.get("dflash_pack") == "qwen4-35b-a3b-dflash2-q8_0.pack", "dflash2 pack name")
    check(conf.get("rocm_prefix") == "ubuntu-amd-ai-setup/rocm-10.2.0", "reuses parent ROCm prefix read-only")
    check(conf.get("strata_commit") == "47f448fa", "Strata commit pinned to 440257's")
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


def main() -> int:
    test_profile()
    test_draft_vocab()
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
