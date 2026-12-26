#!/usr/bin/env python3
"""bench-token.py 的本地单元测试（不联网、不连远端）。

用假的 get/post 替换 HTTP 层，检查 main() 实际发出的请求序列：

  1. full 模式固定 3 轮 256K 冷预填（每轮不同随机 token、cache_prompt=false）
     + 1 轮 2048 短上下文对照；**不再出现** ctl-CACHEHIT / run-final。
  2. BENCH_RUNS=N 时主测轮数随 N 变，短对照恒为 1 轮。
  3. quick 模式只发 1 轮（16K）。
  4. 每轮服务端回读的 cache_n 都是 0（no_cache_verified=true）。

用法：
    py -3 scripts/test-bench-token.py        # Windows
    python3 scripts/test-bench-token.py      # Linux
"""

import importlib.util
import io
import json
import os
import sys
import tempfile
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = os.path.join(HERE, "bench-token.py")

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
    spec = importlib.util.spec_from_file_location("bench_token_under_test", TARGET)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_main(env):
    """跑一次 main()，返回 (请求负载列表, 打印出的 JSON 行列表)。"""
    mod = load_with(env)
    calls = []

    def fake_get(path, timeout=60):
        if path == "/props":
            return {"n_ctx": 262144, "total_slots": 3, "n_vocab": 151936}
        return {"status": "ok"}

    def fake_post(path, payload, timeout=7200):
        calls.append(payload)
        n = len(payload["prompt"])
        return {
            "timings": {
                "prompt_n": n,
                "prompt_ms": 1000.0,
                "cache_n": 0,
                "predicted_n": 256,
                "predicted_ms": 2000.0,
                "draft_n": 199,
                "draft_n_accepted": 199,
            },
            "error": None,
        }, 3.0

    mod.get = fake_get
    mod.post = fake_post

    buf = io.StringIO()
    with redirect_stdout(buf):
        mod.main()
    rows = []
    for line in buf.getvalue().splitlines():
        line = line.strip()
        if line.startswith("{"):
            rows.append(json.loads(line))
    return calls, rows


def base_env(tmpdir, **over):
    key = os.path.join(tmpdir, "api-key")
    with open(key, "w") as f:
        f.write("dummy-key\n")
    env = {
        "BENCH_API_KEY_FILE": key,
        "BENCH_OUT": os.path.join(tmpdir, "bench-results.jsonl"),
        "BENCH_URL": "http://127.0.0.1:1",     # 不会被用到（HTTP 已被替换）
        "BENCH_MODE": "full",
        "BENCH_RUNS": "3",
        "BENCH_PROMPT_TOKENS": "256000",
        "BENCH_NPREDICT": "256",
    }
    env.update(over)
    return env


def test_full_mode():
    print("[1] full 模式：3 轮 256K + 1 轮 2K 对照")
    with tempfile.TemporaryDirectory() as td:
        calls, rows = run_main(base_env(td))

        labels = [r["label"] for r in rows]
        check(len(calls) == 4, "共发出 4 个请求（3 主测 + 1 短对照），实际 %d" % len(calls))
        check(labels == ["run1-256k-nocache", "run2-256k-nocache",
                         "run3-256k-nocache", "ctl-2k-nocache"],
              "轮次标签顺序正确，实际 %s" % labels)
        check("ctl-CACHEHIT" not in labels, "不再有 ctl-CACHEHIT 轮")
        check(not any(l.startswith("run-final") for l in labels), "不再有 run-final 轮")

        main3 = calls[:3]
        check(all(len(c["prompt"]) == 256000 for c in main3), "前三轮都是 256000 token")
        check(all(c["cache_prompt"] is False for c in calls), "所有请求都显式 cache_prompt=false")
        check(len({tuple(c["prompt"][:64]) for c in main3}) == 3,
              "三轮用的是不同的随机 token 序列（seed 各不相同）")
        check(all(c["seed"] != main3[0]["seed"] for c in main3[1:]), "三轮 seed 互不相同")
        check(len(calls[3]["prompt"]) == 2048, "第 4 轮是 2048 token 短对照")
        check(all(r["no_cache_verified"] for r in rows), "每轮回读 cache_n 都是 0")


def test_runs_option():
    print("[2] BENCH_RUNS 可调（主测轮数随 N 变，短对照恒 1 轮）")
    with tempfile.TemporaryDirectory() as td:
        calls, rows = run_main(base_env(td, BENCH_RUNS="5"))
        check(len(calls) == 6, "RUNS=5 → 6 个请求（5 主测 + 1 对照），实际 %d" % len(calls))
        check([r["label"] for r in rows][:5] == ["run%d-256k-nocache" % i for i in range(1, 6)],
              "RUNS=5 时主测标签为 run1..run5")

    with tempfile.TemporaryDirectory() as td:
        calls, _ = run_main(base_env(td, BENCH_RUNS="1"))
        check(len(calls) == 2, "RUNS=1 → 2 个请求（1 主测 + 1 对照），实际 %d" % len(calls))


def test_quick_mode():
    print("[3] quick 模式：只发 1 轮 16K")
    with tempfile.TemporaryDirectory() as td:
        calls, rows = run_main(base_env(td, BENCH_MODE="quick",
                                         BENCH_PROMPT_TOKENS="16384", BENCH_RUNS="1"))
        check(len(calls) == 1, "quick 只发 1 个请求，实际 %d" % len(calls))
        check(len(calls[0]["prompt"]) == 16384, "quick 用 16384 token")
        check(rows[0]["label"] == "CAL-nocache", "quick 轮标签是 CAL-nocache，实际 %s" % rows[0]["label"])


def test_no_fast_mode():
    print("[4] 不再存在 fast 模式")
    with open(TARGET, "r", encoding="utf-8") as f:
        src = f.read()
    check('MODE == "fast"' not in src, "源码里没有 fast 模式分支")
    check('run("ctl-CACHEHIT"' not in src, "没有 ctl-CACHEHIT 轮的调用")
    check('run("run-final' not in src, "没有 run-final 轮的调用")


def main():
    print("== bench-token.py 本地单元测试 ==")
    test_full_mode()
    test_runs_option()
    test_quick_mode()
    test_no_fast_mode()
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
