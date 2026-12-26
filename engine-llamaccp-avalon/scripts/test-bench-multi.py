#!/usr/bin/env python3
"""bench-multi.py 的本地单元测试（不联网、不连远端）。

用假的 get/post 替换 HTTP 层，检查 main() 实际发出的请求形态与落盘记录：

  1. 默认模式：每轮发 STREAMS 路并发请求（标签 s1..sN、cache_prompt=false、
     每路随机 token 互不相同），轮数随 BENCH_RUNS 变。
  2. BENCH_ROLES 角色规格：每路 prompt 长度 / n_predict 按角色走，标签正确。
  3. shared 模式：同一轮所有流共享同一段前缀、后缀互不相同、cache_prompt=true；
     前缀跨轮相同（后续轮才有机会命中缓存）。
  4. slot 守卫：/props total_slots < 流数时拒绝运行、不发任何请求。
  5. 每轮写一条批汇总记录（聚合吞吐 / slot 分布 / 每路记录齐全）。

用法：
    py -3 scripts/test-bench-multi.py        # Windows
    python3 scripts/test-bench-multi.py      # Linux
"""

import importlib.util
import io
import json
import os
import sys
import tempfile
import threading
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = os.path.join(HERE, "bench-multi.py")

FAILURES = []


def check(cond, msg):
    if cond:
        print("  PASS  %s" % msg)
    else:
        print("  FAIL  %s" % msg)
        FAILURES.append(msg)


def load_with(env):
    """按给定环境变量重新加载被测模块（模块在 import 时读环境）。"""
    os.environ.update(env)
    spec = importlib.util.spec_from_file_location("bench_multi_under_test", TARGET)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_main(env, slots=3):
    """跑一次 main()，返回 (返回码, 请求负载列表, 打印输出, 结果文件路径)。"""
    mod = load_with(env)
    calls = []
    lock = threading.Lock()
    seq = [0]

    def fake_get(path, timeout=60):
        if path == "/props":
            return {"n_ctx": 262144, "total_slots": slots, "n_vocab": 151936}
        return {"status": "ok"}

    def fake_post(path, payload, timeout=7200):
        with lock:
            seq[0] += 1
            calls.append(payload)
            slot = seq[0] % max(slots, 1)
        n = len(payload["prompt"])
        return {
            "timings": {
                "prompt_n": n,
                "prompt_ms": 1000.0,
                "cache_n": 0,
                "predicted_n": payload["n_predict"],
                "predicted_ms": 2000.0,
                "draft_n": 100,
                "draft_n_accepted": 100,
            },
            "id_slot": slot,
            "error": None,
        }, 3.0

    mod.get = fake_get
    mod.post = fake_post
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = mod.main()
    return rc, calls, buf.getvalue(), env["BENCH_OUT"]


def base_env(tmpdir, **over):
    key = os.path.join(tmpdir, "api-key")
    with open(key, "w") as f:
        f.write("dummy-key\n")
    env = {
        "BENCH_API_KEY_FILE": key,
        "BENCH_OUT": os.path.join(tmpdir, "bench-multi-results.jsonl"),
        "BENCH_URL": "http://127.0.0.1:1",     # 不会被用到（HTTP 已被替换）
        "BENCH_STREAMS": "3",
        "BENCH_PROMPT_TOKENS": "16384",
        "BENCH_NPREDICT": "512",
        "BENCH_RUNS": "2",
        "BENCH_ROLES": "",
        "BENCH_SHARED": "0",
        "BENCH_SHARED_TOKENS": "8192",
        "BENCH_SUFFIX_TOKENS": "1024",
    }
    env.update(over)
    return env


def read_rows(out_path):
    with open(out_path) as f:
        return [json.loads(line) for line in f if line.strip()]


def test_default_mode():
    print("[1] 默认模式：每轮 3 路并发（独立随机 token、cache_prompt=false）")
    with tempfile.TemporaryDirectory() as td:
        rc, calls, out, out_path = run_main(base_env(td))
        check(rc == 0, "main 返回 0")
        check(len(calls) == 6, "RUNS=2 x 3 路 = 6 个请求，实际 %d" % len(calls))
        check(all(len(c["prompt"]) == 16384 for c in calls), "每路 prompt 都是 16384 token")
        check(all(c["n_predict"] == 512 for c in calls), "每路 n_predict=512")
        check(all(c["cache_prompt"] is False for c in calls), "所有请求都显式 cache_prompt=false")
        check(len({tuple(c["prompt"][:64]) for c in calls}) == 6,
              "6 个请求用的是互不相同的随机 token 序列")
        rows = read_rows(out_path)
        streams = [r for r in rows if r.get("kind") != "batch-summary"]
        check(len(streams) == 6, "落盘 6 条每路记录，实际 %d" % len(streams))
        check({r["role"] for r in streams} == {"s1", "s2", "s3"}, "默认标签为 s1/s2/s3")
        check(all(r["no_cache_verified"] for r in streams), "独立模式 cache_n 全为 0")


def test_roles_mode():
    print("[2] BENCH_ROLES 角色规格：主 16K/512 + 两子 8K/2048")
    with tempfile.TemporaryDirectory() as td:
        env = base_env(td, BENCH_ROLES="main:16384:512,sub1:8192:2048,sub2:8192:2048",
                       BENCH_RUNS="1")
        rc, calls, out, out_path = run_main(env)
        check(rc == 0, "main 返回 0")
        check(len(calls) == 3, "1 轮 x 3 路 = 3 个请求，实际 %d" % len(calls))
        lens = sorted(len(c["prompt"]) for c in calls)
        check(lens == [8192, 8192, 16384], "prompt 长度按角色走，实际 %s" % lens)
        preds = sorted(c["n_predict"] for c in calls)
        check(preds == [512, 2048, 2048], "n_predict 按角色走，实际 %s" % preds)
        rows = read_rows(out_path)
        streams = [r for r in rows if r.get("kind") != "batch-summary"]
        check({r["role"] for r in streams} == {"main", "sub1", "sub2"},
              "角色标签为 main/sub1/sub2")
        by_role = {r["role"]: r for r in streams}
        check(by_role["main"]["prompt_tokens_sent"] == 16384
              and by_role["sub1"]["prompt_tokens_sent"] == 8192,
              "记录里每路发送的 token 数与角色一致")


def test_shared_mode():
    print("[3] shared 模式：同前缀、异后缀、cache_prompt=true")
    with tempfile.TemporaryDirectory() as td:
        env = base_env(td, BENCH_SHARED="1", BENCH_SHARED_TOKENS="4096",
                       BENCH_SUFFIX_TOKENS="512", BENCH_RUNS="2")
        rc, calls, out, out_path = run_main(env)
        check(rc == 0, "main 返回 0")
        check(all(len(c["prompt"]) == 4608 for c in calls),
              "每路 prompt = 4096 前缀 + 512 后缀 = 4608 token")
        check(all(c["cache_prompt"] is True for c in calls), "shared 模式 cache_prompt=true")
        prefixes = {tuple(c["prompt"][:4096]) for c in calls}
        check(len(prefixes) == 1, "所有轮所有流共享同一段前缀（跨轮相同，缓存才可能命中）")
        suffixes = {tuple(c["prompt"][4096:]) for c in calls}
        check(len(suffixes) == 6, "6 个请求的后缀互不相同，实际 %d 种" % len(suffixes))


def test_slot_guard():
    print("[4] slot 守卫：total_slots < 流数时拒绝运行")
    with tempfile.TemporaryDirectory() as td:
        rc, calls, out, out_path = run_main(base_env(td, BENCH_RUNS="1"), slots=1)
        check(rc == 1, "槽位不足时返回非 0")
        check(len(calls) == 0, "没有发出任何请求")
        check("parallel_slots" in out, "输出里提示调大 parallel_slots")


def test_batch_summary():
    print("[5] 每轮一条批汇总记录")
    with tempfile.TemporaryDirectory() as td:
        rc, calls, out, out_path = run_main(base_env(td, BENCH_RUNS="2"))
        rows = read_rows(out_path)
        summaries = [r for r in rows if r.get("kind") == "batch-summary"]
        check(len(summaries) == 2, "2 轮 → 2 条批汇总，实际 %d" % len(summaries))
        check(summaries[0]["streams"] == 3, "批汇总记录 3 路流")
        check(summaries[0]["aggregate_prefill_tps"] > 0
              and summaries[0]["aggregate_decode_tps"] > 0, "聚合吞吐为正")
        check(summaries[0]["slot_ids"] == [0, 1, 2] or set(summaries[0]["slot_ids"]) == {0, 1, 2},
              "批汇总记录每路落到的 slot，实际 %s" % summaries[0]["slot_ids"])
        check(out.count("ALL DONE") == 1, "打印 ALL DONE")


def main():
    print("== bench-multi.py 本地单元测试 ==")
    test_default_mode()
    test_roles_mode()
    test_shared_mode()
    test_slot_guard()
    test_batch_summary()
    print()
    if FAILURES:
        print("FAILED: %d 项断言未通过" % len(FAILURES))
        for m in FAILURES:
            print("  - %s" % m)
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())