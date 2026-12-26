#!/usr/bin/env python3
"""Avalon llama-server 多流（多智能体并发）token 性能基准（prefill / decode）。

在**远端**运行（本文件由 scripts/bench-multi.sh 上传后执行），直接压测已部署的
llama-server HTTP 接口。单流版本是 scripts/bench-token.py，两者口径一致、可直接对照。

测的是什么
----------
典型的智能体部署是一个主 agent 编排、多个子 agent 并行干活，即 N 路会话
**同时**打到同一个 llama-server。本脚本用 N 个并发 HTTP 请求模拟（默认 3 = 1 主 + 2 子）：

  * 每路流占用一个服务端 slot，响应里的 id_slot 会被记录，用来验证确实落在不同槽；
    槽数不足时任务会排队（服务端 defer），本脚本会直接拒绝运行而不是给出误导性数字。
  * 每路流的指标（服务端 timings 记账，与单流基准同口径）：
      prefill_tps                  该路 prompt 的冷预填速度
      decode_tps_output            该路出字速度（含投机解码命中的 token）
      decode_tps_true_model_steps  真实主模型前向步数 / 秒
      client_wall_s                该路客户端视角的端到端 wall 时间
  * 每批的聚合口径：
      aggregate_prefill_tps        所有流 prompt token 总和 / 批 wall 时间
      aggregate_decode_tps         所有流生成 token 总和 / 批 wall 时间
    与单流基准（bench-token.py / BASELINE.md）对比，就能看出"并发让每路慢多少、
    总吞吐赚多少"。

两种模式
--------
independent（默认）
    每路用完全不同的随机 token + cache_prompt=false，断言 cache_n=0 —— 与单流
    基准相同的"无缓存"口径，测纯并发。
shared（--shared）
    所有流共享同一段随机前缀（BENCH_SHARED_TOKENS，跨轮相同）+ 每路各一段不同的
    随机后缀（BENCH_SUFFIX_TOKENS），cache_prompt=true —— 模拟主子 agent 共享
    系统提示/共享上下文的真实形态，观察 prompt cache 是否命中（cache_n 如实上报，
    不做假设）。此模式下每路 prompt 长度 = 前缀 + 后缀，role 的 prompt_tokens 被忽略。

角色规格
--------
BENCH_ROLES="label:prompt_tokens:predict_tokens[,label:prompt_tokens:predict_tokens...]"
例：main:16384:512,sub1:8192:2048,sub2:8192:2048（1 主 + 2 子：主大上下文短输出，
子 agent 中等上下文长输出）。不指定时按 BENCH_STREAMS 路统一使用 BENCH_PROMPT_TOKENS /
BENCH_NPREDICT（标签 s1..sN）。

结果
----
写入 BENCH_OUT（默认 /tmp/bench-multi-results.jsonl）：每路流一行 + 每轮一行批汇总
（kind=batch-summary）；结束时打印按角色的跨轮均值与批聚合均值。
"""

import json
import os
import random
import sys
import threading
import time
import urllib.request

BASE = os.environ.get("BENCH_URL", "http://127.0.0.1:8080").rstrip("/")
STREAMS = int(os.environ.get("BENCH_STREAMS", "3"))
NPREDICT = int(os.environ.get("BENCH_NPREDICT", "512"))
PROMPT_TOKENS = int(os.environ.get("BENCH_PROMPT_TOKENS", "16384"))
RUNS = int(os.environ.get("BENCH_RUNS", "3"))
ROLES = os.environ.get("BENCH_ROLES", "").strip()
SHARED = os.environ.get("BENCH_SHARED", "0") == "1"
SHARED_TOKENS = int(os.environ.get("BENCH_SHARED_TOKENS", "8192"))
SUFFIX_TOKENS = int(os.environ.get("BENCH_SUFFIX_TOKENS", "1024"))
SEED_BASE = int(os.environ.get("BENCH_SEED_BASE", "3001"))
OUT = os.environ.get("BENCH_OUT", "/tmp/bench-multi-results.jsonl")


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
VRAM_USED = "/sys/class/drm/card1/device/mem_info_vram_used"
VRAM_TOTAL = "/sys/class/drm/card1/device/mem_info_vram_total"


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
    """整批请求期间采样显存/内存峰值。"""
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


def parse_roles():
    """返回 [(label, prompt_tokens, predict_tokens), ...]。"""
    roles = []
    if ROLES:
        for part in ROLES.split(","):
            part = part.strip()
            if not part:
                continue
            fields = part.split(":")
            if len(fields) != 3:
                raise SystemExit("BENCH_ROLES 格式错误：%r（应为 label:prompt:predict）" % part)
            try:
                roles.append((fields[0].strip(), int(fields[1]), int(fields[2])))
            except ValueError:
                raise SystemExit("BENCH_ROLES 数值解析失败：%r" % part)
    else:
        for i in range(STREAMS):
            roles.append(("s%d" % (i + 1), PROMPT_TOKENS, NPREDICT))
    if not roles:
        raise SystemExit("没有要测的流（BENCH_ROLES 为空且 BENCH_STREAMS<=0？）")
    return roles


def run_stream(role, toks, seed, cache_prompt, barrier, t0, results, lock):
    """一路流：等所有流就位后同时发请求，解析服务端 timings 记账。"""
    label, _, npredict = role
    payload = {
        "prompt": toks,
        "n_predict": npredict,
        "cache_prompt": cache_prompt,
        "temperature": 0.0,
        "seed": seed,
        "ignore_eos": True,
        "stream": False,
    }
    barrier.wait()  # 所有流同时开火，保证真并发
    try:
        resp, wall = post("/completion", payload)
    except Exception as e:  # 任何异常都如实记录，不中断其它流
        resp, wall = {"error": "request failed: %s" % e}, time.time() - t0
    t = resp.get("timings", {}) or {}
    pn = t.get("prompt_n", 0)
    pms = t.get("prompt_ms", 0.0)
    cn = t.get("cache_n", 0)
    pred_n = t.get("predicted_n", 0)
    pred_ms = t.get("predicted_ms", 0.0)
    draft_n = t.get("draft_n", 0)
    draft_acc = t.get("draft_n_accepted", 0)
    steps = max(pred_n - draft_acc, 0)
    rec = {
        "role": label,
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
        "client_wall_s": wall,
        "client_recv_offset_s": time.time() - t0,
        "id_slot": resp.get("id_slot"),
        "error": resp.get("error"),
    }
    with lock:
        results.append(rec)


def run_batch(run_idx, roles, vmax):
    """一轮并发批：所有流同时开火。返回 (按角色排序的每路结果, 批 wall, sampler, 模式名)。"""
    mode = "shared" if SHARED else "independent"
    cache_prompt = SHARED  # independent 强制 false（断言 cache_n=0）；shared 开启以观察命中
    prompts, seeds = [], []
    if SHARED:
        # 前缀跨轮相同（让后续轮有机会命中 prompt cache），每轮每路的后缀随机。
        prefix = make_tokens(SHARED_TOKENS, SEED_BASE, vmax)
        for i in range(len(roles)):
            seed = SEED_BASE + run_idx * 100 + i
            prompts.append(prefix + make_tokens(SUFFIX_TOKENS, seed + 5000, vmax))
            seeds.append(seed)
    else:
        for i in range(len(roles)):
            seed = SEED_BASE + run_idx * 100 + i
            prompts.append(make_tokens(roles[i][1], seed, vmax))
            seeds.append(seed)

    results, lock = [], threading.Lock()
    t0 = time.time()
    barrier = threading.Barrier(len(roles))
    sampler = Sampler()
    sampler.start()
    threads = []
    for role, toks, seed in zip(roles, prompts, seeds):
        th = threading.Thread(target=run_stream,
                              args=(role, toks, seed, cache_prompt, barrier, t0, results, lock))
        th.start()
        threads.append(th)
    for th in threads:
        th.join()
    sampler.stop_flag = True
    time.sleep(0.1)
    wall = time.time() - t0
    order = [x[0] for x in roles]
    results.sort(key=lambda r: order.index(r["role"]))
    return results, wall, sampler, mode


def brief(o):
    acc = "n/a" if o.get("draft_accept_rate") is None else "%.1f%%" % (100 * o["draft_accept_rate"])
    print("  [%s] %-8s prefill %7d tok %6.2fs -> %7.1f t/s | decode %4d tok %5.2fs -> %6.2f t/s "
          "(true steps %3d -> %5.2f/s) | cache_n=%-6d slot=%-4s draft=%s"
          % (o.get("batch", "?"), o["role"], o["prompt_n_evaluated"], o["prefill_ms"] / 1000.0,
             o["prefill_tps"], o["predicted_n"], o["decode_ms"] / 1000.0, o["decode_tps_output"],
             o["true_decode_steps"], o["decode_tps_true_model_steps"],
             o["cache_n"], o.get("id_slot"), acc), flush=True)


def main():
    roles = parse_roles()
    p = get("/props")
    vmax = vocab_size(p)
    slots = p.get("total_slots")
    n_ctx = p.get("n_ctx") or (p.get("default_generation_settings", {}) or {}).get("n_ctx")
    mode = "shared" if SHARED else "independent"
    print("服务端: n_ctx=%s slots=%s vocab=%s | mode=%s runs=%d"
          % (n_ctx, slots, vmax, mode, RUNS), flush=True)
    if slots is not None and int(slots) < len(roles):
        print("ERROR: 服务端只有 %s 个 slot，需要 %d 路并发。多出的流会排队（defer），"
              "测不出真并发。" % (slots, len(roles)), flush=True)
        print("       请把 config/llm.conf 的 parallel_slots 提到 >= %d，重新生成并重启服务后再测。"
              % len(roles), flush=True)
        return 1
    print("服务健康: %s" % get("/health"), flush=True)
    for label, pt, np_ in roles:
        note = "" if not SHARED else "（shared 模式实际长度 = 前缀+后缀）"
        print("  流 %-8s prompt=%d predict=%d%s" % (label, pt, np_, note), flush=True)
    open(OUT, "w").close()

    all_recs = []
    batch_summaries = []
    for run_idx in range(RUNS):
        results, wall, sampler, mode_b = run_batch(run_idx, roles, vmax)
        prompt_total = sum(r["prompt_n_evaluated"] for r in results)
        pred_total = sum(r["predicted_n"] for r in results)
        summary = {
            "kind": "batch-summary",
            "batch": run_idx + 1,
            "mode": mode_b,
            "streams": len(roles),
            "roles": [r[0] for r in roles],
            "wall_s": wall,
            "prompt_tokens_total": prompt_total,
            "predicted_total": pred_total,
            "aggregate_prefill_tps": (prompt_total / wall) if wall > 0 else 0.0,
            "aggregate_decode_tps": (pred_total / wall) if wall > 0 else 0.0,
            "slot_ids": [r.get("id_slot") for r in results],
            "any_error": any(r["error"] for r in results),
            "vram_peak_bytes": max((x.get("vram_used", 0) for x in sampler.samples), default=0),
            "mem_available_min_bytes": min((x.get("mem_available", 0) for x in sampler.samples), default=0),
        }
        with open(OUT, "a") as f:
            for r in results:
                r["batch"] = run_idx + 1
                r["mode"] = mode_b
                all_recs.append(r)
                f.write(json.dumps(r) + "\n")
            f.write(json.dumps(summary) + "\n")
        batch_summaries.append(summary)
        for r in results:
            brief(r)
        print("  [批 %d] wall %.2fs | prefill 合计 %d tok -> 聚合 %7.1f t/s | "
              "decode 合计 %d tok -> 聚合 %6.2f t/s | slots=%s%s"
              % (run_idx + 1, wall, prompt_total, summary["aggregate_prefill_tps"],
                 pred_total, summary["aggregate_decode_tps"], summary["slot_ids"],
                 " | 有错误!" if summary["any_error"] else ""), flush=True)

    print()
    print("== 跨轮均值（%d 轮）==" % RUNS, flush=True)
    for label, _pt, _np in roles:
        recs = [r for r in all_recs if r["role"] == label]
        if not recs:
            continue
        n = len(recs)
        pf = sum(r["prefill_tps"] for r in recs) / n
        dc = sum(r["decode_tps_output"] for r in recs) / n
        wl = sum(r["client_wall_s"] for r in recs) / n
        print("  %-8s prefill 均值 %7.1f t/s | 出字 均值 %6.2f t/s | 端到端 均值 %6.2fs"
              % (label, pf, dc, wl), flush=True)
    bw = sum(s["wall_s"] for s in batch_summaries) / len(batch_summaries)
    ap = sum(s["aggregate_prefill_tps"] for s in batch_summaries) / len(batch_summaries)
    ad = sum(s["aggregate_decode_tps"] for s in batch_summaries) / len(batch_summaries)
    print("  批       wall 均值 %6.2fs | 聚合 prefill 均值 %7.1f t/s | 聚合出字 均值 %6.2f t/s"
          % (bw, ap, ad), flush=True)
    print("ALL DONE -> %s" % OUT, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())