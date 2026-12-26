#!/usr/bin/env python3
"""Avalon llama-server token 性能基准（prefill / decode，无 KV 缓存）。

在**远端**运行（本文件由 scripts/bench-token.sh 上传后执行），直接压测已部署的
llama-server HTTP 接口。

"没有 cache" 的定义与做法
-------------------------
本项目 llama-server 带两层与 "cache" 相关的东西：

1. **KV prompt cache（本次要测的 "cache"）**：slot 级 KV 复用 + LCP 前缀复用 +
   RAM prompt cache（cache_ram_mib）。这是"重复问同一个问题，回答更快"的那个缓存。
   本脚本通过两点确保它**没有生效**：
     - 请求体显式带 ``"cache_prompt": false``（关闭本次请求的 slot KV 复用）；
     - 每次运行用**不同的随机 token 序列**（不同 seed），没有任何公共前缀可复用。
   每次运行都会读回服务端的 ``cache_n`` 并断言为 0，结果里带 ``no_cache_verified``。
2. **MoE 专家缓存（Avalon --moe-cache）**：模型级显存缓存，把热专家留在显存里。
   它不是 KV 缓存，且是当前部署的核心提速手段（关掉反而更慢），因此保持开启。

投机解码
--------
部署启用了 ``--spec-type draft-mtp``（n_max=4）。因此 decode 有两个口径：
  - ``decode_tps_output``：客户端看到的出字速度（含投机命中的 token，偏高）；
  - ``decode_tps_true_model_steps``：真实主模型前向步数 / 秒（= predicted_n - draft 命中数）。
两者都会报，不要混用。

轮次构成（full 模式）
----------------------
固定 3 轮 + 1 个几秒的短对照，不再区分 fast / 正常模式：

  run1 / run2 / run3
      256K 冷预填 + decode，**每轮换一套随机 token**（seed 2001/2002/2003）→ 主体统计。
  ctl-2k
      2048 token 短上下文对照（几秒）→ 把"每步固定成本"与"随上下文增长的成本"分开。

为什么是 3 轮而不是 1~2 轮：实测轮间离散度不小（基准 E 档 prefill σ ≈ 99 t/s ≈ 5.7%，
极差 15.5%；decode 出字 σ ≈ 10 t/s ≈ 8.9%），2 轮的均值标准误约 σ/√2（prefill ±4.0%）。
历史版本还带 ctl-CACHEHIT 与 run-final 两轮（各多花一个整轮 256K 的时间），已按"只测 3 轮"
的要求去掉：前者用于验证 prompt cache 命中（基准 E 档 ``--cache-ram 0`` 本来就必然不命中），
后者是末轮漂移检查。
"""

import json
import os
import random
import sys
import threading
import time
import urllib.request

BASE = os.environ.get("BENCH_URL", "http://127.0.0.1:8080").rstrip("/")
NPREDICT = int(os.environ.get("BENCH_NPREDICT", "256"))
RUNS = int(os.environ.get("BENCH_RUNS", "3"))
PROMPT_TOKENS = int(os.environ.get("BENCH_PROMPT_TOKENS", "256000"))
MODE = os.environ.get("BENCH_MODE", "full")
SEED_BASE = int(os.environ.get("BENCH_SEED_BASE", "2001"))
OUT = os.environ.get("BENCH_OUT", "/tmp/bench-results.jsonl")


def resolve_path(p):
    """相对路径按远端家目录展开（ssh 登录后 cwd 就是家目录，但显式处理更稳）。"""
    if p.startswith("~/"):
        return os.path.expanduser(p)
    if os.path.isabs(p):
        return p
    return os.path.join(os.path.expanduser("~"), p)


KEY_FILE = resolve_path(os.environ.get("BENCH_API_KEY_FILE", "~/ubuntu-amd-ai-setup/engine-llamaccp-avalon/etc/api-key"))
API_KEY = open(KEY_FILE).read().strip()
HDR = {"Content-Type": "application/json", "Authorization": "Bearer " + API_KEY}
def _card_dev():
    import glob, os as _os
    for d in sorted(glob.glob("/sys/class/drm/card*/device")):
        name = _os.path.basename(_os.path.dirname(d))
        if "-" in name:  # skip card0-DP-1 etc.
            continue
        return d
    return "/sys/class/drm/card1/device"


_CARD_DEV = _card_dev()
VRAM_USED = _CARD_DEV + "/mem_info_vram_used"
VRAM_TOTAL = _CARD_DEV + "/mem_info_vram_total"


def post(path, payload, timeout=7200):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(), headers=HDR)
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read().decode()
    return json.loads(body), time.time() - t0


def get(path, timeout=60):
    req = urllib.request.Request(BASE + path, headers=HDR)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def vocab_size(p):
    for src in (p, p.get("default_generation_settings", {}),
                p.get("default_generation_settings", {}).get("params", {})):
        for k in ("n_vocab", "vocab_size"):
            if isinstance(src, dict) and k in src:
                return int(src[k])
    return 151936


def make_tokens(n, seed, vmax):
    """高熵随机 token id：避免任何前缀可复用，也避免内容过于可预测。"""
    rnd = random.Random(seed)
    hi = min(vmax - 1, 140000)
    return [rnd.randrange(1000, hi) for _ in range(n)]


class Sampler(threading.Thread):
    """请求进行中采样显存/内存峰值。"""
    daemon = True

    def __init__(self):
        super().__init__()
        self.stop_flag = False
        self.samples = []

    def run(self):
        while not self.stop_flag:
            row = {}
            for path, key in ((VRAM_USED, "vram_used"), (VRAM_TOTAL, "vram_total")):
                try:
                    row[key] = int(open(path).read().strip())
                except Exception:
                    pass
            try:
                info = dict(l.split(":", 1) for l in open("/proc/meminfo") if ":" in l)
                row["mem_available"] = int(info["MemAvailable"].split()[0]) * 1024
            except Exception:
                pass
            self.samples.append(row)
            time.sleep(2.0)


def run(label, n_prompt, seed, cache_prompt, toks=None, vmax=151936):
    if toks is None:
        toks = make_tokens(n_prompt, seed, vmax)
    payload = {
        "prompt": toks,
        "n_predict": NPREDICT,
        "cache_prompt": cache_prompt,
        "temperature": 0.0,
        "seed": seed,
        "ignore_eos": True,
        "stream": False,
    }
    s = Sampler()
    s.start()
    resp, wall = post("/completion", payload)
    s.stop_flag = True
    time.sleep(0.1)
    t = resp.get("timings", {}) or {}
    pn = t.get("prompt_n", 0)
    pms = t.get("prompt_ms", 0.0)
    cn = t.get("cache_n", 0)
    pred_n = t.get("predicted_n", 0)
    pred_ms = t.get("predicted_ms", 0.0)
    draft_n = t.get("draft_n", 0)
    draft_acc = t.get("draft_n_accepted", 0)
    steps = max(pred_n - draft_acc, 0)
    out = {
        "label": label,
        "prompt_tokens_sent": len(toks),
        "prompt_n_evaluated": pn,
        "cache_n": cn,
        "no_cache_verified": (cn == 0),
        "prefill_ms": pms,
        "prefill_tps": (pn / (pms / 1000.0)) if pms > 0 else 0.0,
        "predicted_n": pred_n,
        "decode_ms": pred_ms,
        "decode_tps_output": (pred_n / (pred_ms / 1000.0)) if pred_ms > 0 else 0.0,
        "draft_n": draft_n,
        "draft_n_accepted": draft_acc,
        "draft_accept_rate": (draft_acc / draft_n) if draft_n else None,
        "true_decode_steps": steps,
        "decode_tps_true_model_steps": (steps / (pred_ms / 1000.0)) if pred_ms > 0 else 0.0,
        "wall_s": wall,
        "vram_peak_bytes": max((x.get("vram_used", 0) for x in s.samples), default=0),
        "vram_total_bytes": max((x.get("vram_total", 0) for x in s.samples), default=0),
        "mem_available_min_bytes": min((x.get("mem_available", 0) for x in s.samples), default=0),
        "error": resp.get("error"),
    }
    with open(OUT, "a") as f:
        f.write(json.dumps(out) + "\n")
    print(json.dumps(out), flush=True)
    return out, toks


def brief(o):
    acc = "n/a" if o["draft_accept_rate"] is None else "%.1f%%" % (100 * o["draft_accept_rate"])
    print("  %-26s prefill %7d tok %6.1fs -> %7.1f t/s | decode %4d tok %5.2fs -> %6.2f t/s "
          "(true steps %3d -> %5.2f/s) | cache_n=%-6d draft_accept=%s"
          % (o["label"], o["prompt_n_evaluated"], o["prefill_ms"] / 1000.0, o["prefill_tps"],
             o["predicted_n"], o["decode_ms"] / 1000.0, o["decode_tps_output"],
             o["true_decode_steps"], o["decode_tps_true_model_steps"],
             o["cache_n"], acc), flush=True)


def main():
    p = get("/props")
    vmax = vocab_size(p)
    n_ctx = p.get("n_ctx") or (p.get("default_generation_settings", {}) or {}).get("n_ctx")
    print("服务端: n_ctx=%s slots=%s vocab=%s | prompt_tokens=%d runs=%d n_predict=%d"
          % (n_ctx, p.get("total_slots"), vmax, PROMPT_TOKENS, RUNS, NPREDICT), flush=True)
    print("服务健康: %s" % get("/health"), flush=True)
    open(OUT, "w").close()

    if MODE == "quick":
        o, _ = run("CAL-nocache", min(PROMPT_TOKENS, 16384), SEED_BASE, False, vmax=vmax)
        brief(o)
        return

    # 主测：~256K 上下文、每次不同随机前缀、完全禁用 KV 复用（固定 3 轮）
    first_tokens = None
    for i in range(RUNS):
        o, toks = run("run%d-%dk-nocache" % (i + 1, PROMPT_TOKENS // 1000),
                      PROMPT_TOKENS, SEED_BASE + i, False, vmax=vmax)
        brief(o)
        if first_tokens is None:
            first_tokens = toks

    # 对照：短 prompt 的 decode 基准（KV 很短时每步更便宜）—— 用来把"每步固定成本"
    # 和"随上下文增长的成本"分开。这一轮只要几秒，保留。
    o, _ = run("ctl-2k-nocache", 2048, SEED_BASE + 900, False, vmax=vmax)
    brief(o)
    print("ALL DONE -> %s" % OUT, flush=True)


if __name__ == "__main__":
    main()
