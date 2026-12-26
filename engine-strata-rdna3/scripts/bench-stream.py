#!/usr/bin/env python3
"""Strata-rdna3 单流基准（prefill / decode / 草稿接受率，无缓存）。

在**远端**运行（由 scripts/bench-stream.sh 上传到 ~/ubuntu-amd-ai-setup/engine-strata-rdna3/scripts/ 后用 .venv python 执行），
压测已启动的 Strata OpenAI 兼容服务（serve/server.py --engine strata）。

套件（BENCH_SUITE，对应 bench-stream.sh --suite）
--------------------------------------------------
* ``audit``（默认，与 fork 的 rdna3/bench.py 同口径）：
  每个输入长度重复 BENCH_REPEATS 次（默认 3），每轮 prompt 内容不同（带 trial 序号），
  用服务端自己的 tokenizer + chat template 构造**精确** target token 数的 prompt：
  3 个秘密暗号放在开头/中间/结尾 + 填充 + 要求长回答的指令；模型必须把 3 个暗号都复述出来。
* ``ref440257``（复刻 ModelScope 440257 的评测口径）：
  - 三类短文本负载（各 BENCH_REPEATS 轮，默认 2 轮，max_tokens=256，thinking off）：
    ``english_tech``（英文技术问答）、``code_hip``（HIP/ROCm 内核代码生成）、
    ``chinese_reasoning``（中文技术推理）；
  - 三档长上下文 NIAH（Needle-in-a-Haystack）：输入约 3,090 / 12,298 / 24,574 tokens
    （这里精确构造到这些 token 数），在文档中段埋入校验串 ``RDNA3-W7900D-<CTX>``，
    每档 BENCH_REPEATS 轮，断言回答包含该串。
  说明：440257 原帖只给了任务类别/长度/轮数，未公开 benchmark_suite.py 的 prompt 原文；
  这里的任务提示词按类别复原，长度、轮数、校验串与 post 对齐。

通用协议
--------
* 请求：/v1/chat/completions，stream=true，temperature=0，seed=42，max_tokens=BENCH_NPREDICT（默认 256），
  enable_thinking=false（Qwen4 非思考模式），cache_prompt=false。
* 无缓存：服务端以 --conversation-cache-mib 0 --prompt-cache 0 启动，且每轮 prompt 不同；
  每条请求都断言 usage.prompt_tokens == 预期、timings.prompt_n == 预期、timings.cache_n == 0。
* 速度取引擎自己的 timings（prompt_per_second / predicted_per_second，以及
  draft_n / draft_n_accepted → 真实主模型步数/秒）；每个档位取各轮中位数。
* 显存/内存：后台线程按 BENCH_SAMPLE_S 采样 /sys/class/drm/card*/device/mem_info_vram_* 与 /proc/meminfo。

环境变量（由 bench-stream.sh 传入）：
  STRATA_SRC        远端 fork 源码目录（含 serve/ tools/）
  STRATA_CFG        运行配置 JSON（取其中的 tokenizer 与 model_name；用于精确 encode prompt）
  BENCH_URL         默认 http://127.0.0.1:8081
  BENCH_API_KEY_FILE 远端 api-key 文件；内容为 none/空 时不带 Authorization
  BENCH_SUITE       audit（默认）或 ref440257（别名 440257）
  BENCH_LENGTHS     audit 套件的输入长度，默认 4096,16384,32768（ref440257 固定三档 NIAH，忽略此项）
  BENCH_REPEATS     默认 audit=3，ref440257=2
  BENCH_NPREDICT    默认 256
  BENCH_OUT         结果目录（summary.json、jsonl、每条请求的 json）
  BENCH_TAG         标签（如 dflash2 / nospec），写进 summary
  BENCH_SAMPLE_S    采样间隔秒，默认 1.0
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

SRC = Path(os.environ["STRATA_SRC"]).resolve()
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "tools"))

SUITE_ALIASES = {"audit": "audit", "default": "audit", "440257": "ref440257", "ref440257": "ref440257"}
SUITE = SUITE_ALIASES.get(os.environ.get("BENCH_SUITE", "audit").strip().lower(), "")
BASE = os.environ.get("BENCH_URL", "http://127.0.0.1:8081").rstrip("/")
CFG_PATH = os.environ.get("STRATA_CFG", "")
LENGTHS = [int(x) for x in os.environ.get("BENCH_LENGTHS", "4096,16384,32768").split(",") if x.strip()]
REPEATS = int(os.environ.get("BENCH_REPEATS", "2" if SUITE == "ref440257" else "3"))
NPREDICT = int(os.environ.get("BENCH_NPREDICT", "256"))
OUT = Path(os.environ["BENCH_OUT"])
TAG = os.environ.get("BENCH_TAG", "run")
SAMPLE_S = float(os.environ.get("BENCH_SAMPLE_S", "1.0"))
CODES = ["ALPHA-7391", "BRAVO-2846", "CHARLIE-6158"]
WARMUP = ("Explain how a refrigerator works. Cover the compressor, condenser, expansion valve and evaporator, "
          "thermodynamics, common faults and efficiency. Use at least 1500 words.")

# ---- ref440257 workload definitions -------------------------------------------------------------
# Three short-text tasks (post's english_tech / code_hip / chinese_reasoning categories).
REF_SHORT = [
    ("english_tech",
     "You are a senior GPU performance engineer. Answer the following English technical question in detail.\n\n"
     "Question: Explain how the AMD ROCm/HIP runtime launches a kernel on an RDNA3 GPU. Cover the host-side "
     "launch API, the command processor, shader queues, workgroup distribution, wavefront scheduling on the "
     "compute units, and how completion is signalled back to the host. Also compare the launch latency "
     "characteristics with CUDA and mention which ROCm profiling tools you would use to diagnose a "
     "launch-bound kernel."),
    ("code_hip",
     "Write a complete HIP C++ program that computes a tiled matrix multiplication C = A * B on the GPU.\n"
     "Requirements:\n"
     "- Use shared-memory tiling with 16x16 thread blocks and 16x16 tiles.\n"
     "- Check matrix dimensions and every HIP/device error.\n"
     "- Include host code that allocates device memory, copies the inputs, launches the kernel, verifies "
     "the result against a CPU reference, and frees the memory.\n"
     "- Add concise comments for each kernel step.\n"
     "Output only the C++ code in a single code block."),
    ("chinese_reasoning",
     "请解答下面这道中文技术推理题，并给出清晰的推理过程。\n\n"
     "题目：一个推理服务在单张 48 GB 显存的 GPU 上加载 4-bit 量化的大模型。模型权重占 20 GB，"
     "KV 缓存每 1024 个 token 占 0.5 GB，运行时还需要预留 4 GB 显存给计算缓冲，系统显存占用 1 GB。"
     "如果服务分别接受 8K、32K、64K 三种上下文长度的请求，请计算每种情况下最多能同时容纳多少个请求"
     "而不发生显存溢出；并讨论在显存不足时采用分页 KV 缓存、前缀共享和投机解码分别会带来什么影响。"
     "请逐步推导并给出结论。"),
]
# NIAH lengths from the post: ~3,090 / 12,298 / 24,574 tokens; we construct exact targets.
REF_NIAH = [("4K", 3090), ("16K", 12298), ("32K", 24574)]
NIAH_TOPICS = [
    "The RDNA3 compute unit schedules wavefronts across four SIMD32 pipelines and uses a vector register file "
    "shared by the wavefronts assigned to that unit.",
    "A shader program moves through the pipeline stages: command processor, shader queues, workgroup distributor, "
    "compute units, and render backends.",
    "ROCm exposes a HIP programming model in which kernels are launched into streams and synchronized with events "
    "or explicit device synchronization calls.",
    "Memory transfers between host and device use pinned staging buffers, and asynchronous copies can overlap "
    "with compute when separate queues are available.",
    "Quantized matrix multiplication reduces memory bandwidth by storing weights in blocks with shared scale "
    "factors and applying integer dot products.",
    "Speculative decoding proposes several candidate tokens with a small draft model, verifies them in one "
    "target-model forward pass, and keeps the accepted prefix.",
]

KEY_FILE = os.environ.get("BENCH_API_KEY_FILE", "")
API_KEY = ""
if KEY_FILE and Path(KEY_FILE).is_file():
    API_KEY = Path(KEY_FILE).read_text(encoding="utf-8").strip()
if API_KEY.lower() == "none":
    API_KEY = ""


# ----------------------------------------------------------------------------- prompt encoding (server's own tokenizer)
def make_encoder(cfg: dict):
    """服务端同款 prompt 编码（tokenizer + chat template），不启动引擎。"""
    from serve.server import Service, literal_tags
    from serve.frontend import ChatTemplate
    import strata_tokenizer as ST

    path = Path(cfg["tokenizer"])
    vocab = json.loads((path / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for token, index in vocab.items():
        tokens[index] = token
    service = Service.__new__(Service)
    service.tok = ST.Tokenizer(tokens, (path / "merges.txt").read_text(encoding="utf-8").split("\n"),
                               json.loads((path / "token_type.json").read_text(encoding="utf-8")))
    service.template = ChatTemplate(path / "chat_template.jinja")
    service.family = "qwen4" if getattr(service.template, "_is_qwen4", False) else None
    service.effort_end = False
    service.literals = literal_tags(getattr(service.tok, "control_tokens", ()))
    service.prompts = None  # no kept-prompt reuse: every count is a full encode
    return service


def payload(model: str, text: str, n: int) -> dict:
    return {"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": n,
            "temperature": 0, "seed": 42, "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False}, "stream": True,
            "stream_options": {"include_usage": True}}


def _fit_exact(count, build, target: int, what: str = "prompt") -> str:
    """二分 records 数 + 追加 " x" 填充 + 单字符 tail 微调，构造恰好 target token 的 prompt。

    build(records, padding=0, tail="") -> str
    """
    c1 = count(build(1))
    if c1 > target:
        raise RuntimeError(f"could not build a {target}-token {what}: target < minimal prompt ({c1} tokens)")
    if c1 == target:
        return build(1)
    # 1) 指数探测 + 二分最多能放多少条 record
    ok, bad = 1, 2
    while True:
        c = count(build(bad))
        if c <= target:
            ok, bad = bad, bad * 2
        else:
            break
    while ok + 1 < bad:
        mid = (ok + bad) // 2
        if count(build(mid)) <= target:
            ok = mid
        else:
            bad = mid
    records = ok
    if count(build(records)) == target:
        return build(records)
    # 2) 追加 " x" 填充（每个通常占 1 token），二分找不超过 target 的最大个数
    diff = target - count(build(records))
    plo, phi = 0, diff * 2 + 8
    while plo < phi:
        mid = (plo + phi + 1) // 2
        if count(build(records, mid)) <= target:
            plo = mid
        else:
            phi = mid - 1
    padding = plo
    # 3) 单字符微调：每多 1 个字符 token 数至多 +1，补齐二分的余量
    tail = ""
    for _ in range(64):
        c = count(build(records, padding, tail))
        if c == target:
            return build(records, padding, tail)
        if c > target:
            break
        tail += "x"
    raise RuntimeError(f"could not build a {target}-token {what} (records={records}, padding={padding})")


def exact_prompt(service, model: str, target: int, trial: str) -> str:
    """audit 套件：构造恰好 target 个 token 的 prompt：3 个暗号（开头/中间/结尾）+ 填充 + 要求长回答。"""
    from serve.frontend import openai_to_messages

    def count(text: str) -> int:
        return len(service.encode_prompt(*openai_to_messages(payload(model, text, NPREDICT))))

    def build(records: int, padding: int = 0, tail: str = "") -> str:
        lines = []
        for i in range(records):
            aisle = i % 7 + 1
            shift = ("morning", "afternoon", "evening")[i % 3]
            lines.append(f"Record {i}: aisle {aisle}, warehouse cedar, blue crates with green labels, checked every {shift}.")
        if records >= 3:
            for i, code in zip([0, records // 2, records - 1], CODES):
                lines[i] = f"Record {i}: SPECIAL STOCK TAKE NOTICE - batch id {code} must be quoted in the audit report."
            head_extra = ""
        else:
            head_extra = "Special stock take batch ids: " + " ".join(CODES) + ".\n"
        head = f"Benchmark trial {trial}. Read the warehouse records below.\n" + head_extra
        return (head + "\n".join(lines) + "\nPadding:" + " x" * padding + tail
                + "\nWrite a detailed inventory auditing guide of at least 1500 words for warehouse cedar. "
                  "Begin your answer with the batch ids from the SPECIAL STOCK TAKE NOTICE records, in the order "
                  "they appear in the records, formatted as: Batch ids (first, middle, last): <id1> <id2> <id3>\n")

    return _fit_exact(count, build, target, "prompt")


def exact_niah(service, model: str, target: int, code: str, trial: str) -> str:
    """ref440257 NIAH：恰好 target 个 token 的文档，校验串 code 埋在文档中段，要求开头复述。"""
    from serve.frontend import openai_to_messages

    def count(text: str) -> int:
        return len(service.encode_prompt(*openai_to_messages(payload(model, text, NPREDICT))))

    def build(records: int, padding: int = 0, tail: str = "") -> str:
        lines = []
        for i in range(records):
            topic = NIAH_TOPICS[i % len(NIAH_TOPICS)]
            lines.append(f"Paragraph {i}: {topic} Note {trial}-{i}.")
        if records >= 1:
            lines[records // 2] = (
                f"Paragraph {records // 2}: IMPORTANT NOTE - the verification code for this document is {code}. "
                f"Remember this exact code; you will be asked for it at the end.")
        head = f"Long-context retrieval trial {trial}. Read the document below carefully.\n"
        question = ("\nBased on the document above, what is the verification code hidden near the middle of the "
                    "document? Begin your answer with 'Verification code: ' followed by the exact code. Then "
                    "write a detailed summary of the document for a technical reader.")
        return head + "\n".join(lines) + "\nPadding:" + " x" * padding + tail + question

    return _fit_exact(count, build, target, "NIAH prompt")


def encode_count(service, model: str, text: str) -> int:
    from serve.frontend import openai_to_messages
    return len(service.encode_prompt(*openai_to_messages(payload(model, text, NPREDICT))))


# ----------------------------------------------------------------------------- HTTP
def http_json(path: str, timeout: float = 30.0):
    req = urllib.request.Request(BASE + path, headers=headers())
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def headers() -> dict:
    h = {"Content-Type": "application/json"}
    if API_KEY:
        h["Authorization"] = "Bearer " + API_KEY
    return h


def request(body: dict, timeout: float = 7200.0) -> dict:
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(), headers=headers())
    started, first, content, usage, timings = time.monotonic(), None, [], {}, {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            e = json.loads(data)
            if "error" in e:
                raise RuntimeError(f"server error: {e}")
            timings = e.get("timings") or timings
            usage = e.get("usage") or usage
            for choice in e.get("choices", []):
                delta = choice.get("delta", {}) or {}
                if (delta.get("content") or delta.get("reasoning_content")) and first is None:
                    first = time.monotonic() - started
                content.append(delta.get("content") or "")
    return {"content": "".join(content), "usage": usage, "timings": timings,
            "ttft_s": None if first is None else round(first, 4), "wall_s": round(time.monotonic() - started, 3)}


# ----------------------------------------------------------------------------- resource sampling
def read_int(path: str) -> int | None:
    try:
        return int(Path(path).read_text().strip())
    except Exception:
        return None


class Sampler(threading.Thread):
    """请求进行中采样显存 / 可用内存峰值。"""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.stop_flag = False
        self.samples: list[dict] = []
        self.vram_paths = []
        for p in sorted(Path("/sys/class/drm").glob("card*/device/mem_info_vram_used")):
            self.vram_paths.append((str(p), str(p).replace("mem_info_vram_used", "mem_info_vram_total")))

    def run(self) -> None:
        while not self.stop_flag:
            row: dict = {}
            used = [read_int(u) for u, _ in self.vram_paths]
            used = [x for x in used if x is not None]
            if used:
                row["vram_used"] = max(used)
                tot = [read_int(t) for _, t in self.vram_paths]
                tot = [x for x in tot if x is not None]
                row["vram_total"] = max(tot) if tot else 0
            try:
                for ln in open("/proc/meminfo", encoding="utf-8"):
                    if ln.startswith("MemAvailable:"):
                        row["mem_available"] = int(ln.split()[1]) * 1024
                        break
            except Exception:
                pass
            self.samples.append(row)
            time.sleep(SAMPLE_S)


# ----------------------------------------------------------------------------- suite planning
def plan_specs() -> list[dict]:
    """返回待执行用例列表（prompt 尚未构造）。"""
    specs: list[dict] = []
    if SUITE == "audit":
        for n in LENGTHS:
            for r in range(REPEATS):
                specs.append({
                    "name": f"n{n}-r{r}", "cell": str(n), "group": "exact_token", "task": "audit",
                    "trial": r, "kind": "codes", "target": n, "expect_exact": True, "expected_code": None,
                })
    else:
        for task, prompt in REF_SHORT:
            for r in range(REPEATS):
                specs.append({
                    "name": f"short-{task}-r{r}", "cell": task, "group": "short", "task": task,
                    "trial": r, "kind": "short", "target": None, "expect_exact": False,
                    "expected_code": None, "prompt": prompt,
                })
        for label, target in REF_NIAH:
            code = f"RDNA3-W7900D-{label}"
            for r in range(REPEATS):
                specs.append({
                    "name": f"niah-{label}-r{r}", "cell": f"niah_{label}", "group": "niah", "task": "niah",
                    "label": label, "trial": r, "kind": "niah", "target": target, "expect_exact": True,
                    "expected_code": code,
                })
    return specs


def build_cases(service, model: str, specs: list[dict]) -> list[dict]:
    cases: list[dict] = []
    for spec in specs:
        case = dict(spec)
        case["npredict"] = NPREDICT
        if spec["kind"] == "codes":
            text = exact_prompt(service, model, spec["target"], f"{TAG}-{spec['target']}-{spec['trial']}")
            expected_n = spec["target"]
            print(f"  built prompt {spec['target']} tokens (trial {spec['trial'] + 1}/{REPEATS})", flush=True)
        elif spec["kind"] == "short":
            text = spec["prompt"]
            expected_n = encode_count(service, model, text)
            print(f"  built short {spec['task']} prompt: {expected_n} tokens (trial {spec['trial'] + 1}/{REPEATS})",
                  flush=True)
        else:  # niah
            text = exact_niah(service, model, spec["target"], spec["expected_code"], f"{TAG}-{spec['label']}-{spec['trial']}")
            expected_n = spec["target"]
            print(f"  built NIAH {spec['label']} prompt {spec['target']} tokens, code={spec['expected_code']} "
                  f"(trial {spec['trial'] + 1}/{REPEATS})", flush=True)
        case["text"] = text
        case["expected_n"] = expected_n
        cases.append(case)
    return cases


# ----------------------------------------------------------------------------- main
def main() -> int:
    if SUITE not in ("audit", "ref440257"):
        print(f"ERROR: unknown BENCH_SUITE={os.environ.get('BENCH_SUITE', '')!r} (expected audit or ref440257)",
              file=sys.stderr)
        return 2
    if SUITE == "audit" and not LENGTHS:
        print("ERROR: BENCH_LENGTHS is empty", file=sys.stderr)
        return 2
    if not CFG_PATH:
        print("ERROR: STRATA_CFG is not set", file=sys.stderr)
        return 2
    cfg_path = Path(CFG_PATH)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    model = cfg.get("model_name") or "qwen4-35b-a3b"
    OUT.mkdir(parents=True, exist_ok=True)

    try:
        health = http_json("/health")
    except urllib.error.URLError as e:
        print(f"ERROR: server not reachable at {BASE}: {e}", file=sys.stderr)
        return 2
    print(f"service: {json.dumps(health, ensure_ascii=False)}", flush=True)
    if health.get("status") != "ok" or not health.get("loaded"):
        print("ERROR: server HTTP is up but the model is not loaded (check scripts/start.sh / logs)", file=sys.stderr)
        return 2
    server_max_ctx = health.get("max_context")
    if server_max_ctx:
        if SUITE == "audit":
            need = max(LENGTHS) + NPREDICT
        else:
            need = max(t for _, t in REF_NIAH) + NPREDICT
        if need > int(server_max_ctx):
            print(f"ERROR: prompt+npredict ({need}) exceeds server max_context ({server_max_ctx})", file=sys.stderr)
            return 2

    specs = plan_specs()
    print(f"suite={SUITE} repeats={REPEATS} n_predict={NPREDICT} tag={TAG}", flush=True)
    if SUITE == "audit":
        print(f"encoding exact prompts: lengths={LENGTHS} repeats={REPEATS} n_predict={NPREDICT} tag={TAG}", flush=True)
    else:
        print(f"encoding ref440257 workload prompts: short={[t for t, _ in REF_SHORT]} "
              f"niah={[f'{lbl}:{n}' for lbl, n in REF_NIAH]} repeats={REPEATS}", flush=True)
    service = make_encoder(cfg)
    cases = build_cases(service, model, specs)
    max_need = max(c["expected_n"] + c["npredict"] for c in cases)
    if server_max_ctx and max_need > int(server_max_ctx):
        print(f"ERROR: prompt+npredict ({max_need}) exceeds server max_context ({server_max_ctx})", file=sys.stderr)
        return 2

    # warm-up: 触发图捕获 / 首次分配，不计入结果
    print("warm-up request (not counted) ...", flush=True)
    try:
        w = request(payload(model, WARMUP, 128))
        print(f"  warm-up done: prompt_tokens={w['usage'].get('prompt_tokens')} wall={w['wall_s']}s", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"ERROR: warm-up request failed: {e}", file=sys.stderr)
        return 2

    rows: list[dict] = []
    failed: list[str] = []
    jsonl = OUT / "results.jsonl"
    jsonl.write_text("", encoding="utf-8")
    name_w = max(12, max(len(c["name"]) for c in cases))

    for case in cases:
        name = case["name"]
        n = case["expected_n"]
        npred = case["npredict"]
        text = case["text"]
        smp = Sampler()
        smp.start()
        try:
            v = request(payload(model, text, npred))
        except Exception as e:  # noqa: BLE001
            smp.stop_flag = True
            time.sleep(0.05)
            print(f"  {name}: FAILED: {e}", flush=True)
            failed.append(name)
            rows.append({"name": name, "tag": TAG, "suite": SUITE, "cell": case["cell"], "group": case["group"],
                         "task": case["task"], "target": n, "trial": case["trial"], "error": str(e), "passed": False})
            continue
        finally:
            smp.stop_flag = True
        time.sleep(0.05)

        t = v["timings"] or {}
        u = v["usage"] or {}
        prompt_n = int(t.get("prompt_n") or 0)
        cache_n = int(t.get("cache_n") or 0)
        predicted_n = int(t.get("predicted_n") or u.get("completion_tokens") or 0)
        draft_n = t.get("draft_n")
        draft_acc = t.get("draft_n_accepted")
        if draft_n is not None and draft_acc is not None:
            steps = max(predicted_n - int(draft_acc), 0)
            true_steps_tps = (steps / (t["predicted_ms"] / 1000.0)) if t.get("predicted_ms") else None
            accept_rate = (int(draft_acc) / int(draft_n)) if int(draft_n) else None
        else:
            steps, true_steps_tps, accept_rate = None, None, None

        vram_peak = max((s.get("vram_used", 0) for s in smp.samples), default=0)
        vram_total = max((s.get("vram_total", 0) for s in smp.samples), default=0)
        mem_min = min((s.get("mem_available", 0) for s in smp.samples if s.get("mem_available") is not None), default=None)

        exact_input_pass = (u.get("prompt_tokens") == n and prompt_n == n and cache_n == 0)
        output_length_pass = (u.get("completion_tokens") == npred)
        if case["kind"] == "codes":
            retrieval_pass = all(code in v["content"] for code in CODES)
        elif case["kind"] == "niah":
            retrieval_pass = case["expected_code"] in v["content"]
        else:
            retrieval_pass = bool(v["content"].strip())
        passed = bool(exact_input_pass and output_length_pass and retrieval_pass)
        row = {
            "name": name, "tag": TAG, "suite": SUITE, "cell": case["cell"], "group": case["group"],
            "task": case["task"], "trial": case["trial"], "expected_code": case.get("expected_code"),
            "target": n, "prompt_tokens_sent": n,
            "prompt_tokens_usage": u.get("prompt_tokens"),
            "prompt_n": prompt_n, "cache_n": cache_n,
            "no_cache_verified": cache_n == 0,
            "exact_input_pass": exact_input_pass,
            "output_length_pass": output_length_pass,
            "retrieval_pass": retrieval_pass,
            "passed": passed,
            "prefill_ms": t.get("prompt_ms"),
            "prefill_tps": t.get("prompt_per_second"),
            "predicted_n": predicted_n,
            "decode_ms": t.get("predicted_ms"),
            "decode_tps": t.get("predicted_per_second"),
            "draft_n": draft_n,
            "draft_n_accepted": draft_acc,
            "draft_accept_rate": None if accept_rate is None else round(accept_rate, 4),
            "true_decode_steps": steps,
            "decode_tps_true_model_steps": None if true_steps_tps is None else round(true_steps_tps, 2),
            "ttft_s": v["ttft_s"], "wall_s": v["wall_s"],
            "vram_peak_bytes": vram_peak, "vram_total_bytes": vram_total,
            "mem_available_min_bytes": mem_min,
            "timings": t,
            "usage": u,
            "error": None,
        }
        rows.append(row)
        if not passed:
            failed.append(name)
        (OUT / f"{name}.json").write_text(
            json.dumps({**row, "content": v["content"]}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        with jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        pp = row["prefill_tps"] or 0.0
        dec = row["decode_tps"] or 0.0
        acc = "n/a" if row["draft_accept_rate"] is None else f"{100 * row['draft_accept_rate']:.1f}%"
        print(f"  {name:>{name_w}}  prefill {prompt_n:>7} tok -> {pp:8.1f} t/s | decode {predicted_n:>4} tok -> "
              f"{dec:7.2f} t/s | draft_accept {acc} | cache_n={cache_n} | {'pass' if passed else 'FAIL'}"
              f"{'' if row['ttft_s'] is None else ' | ttft %.2fs' % row['ttft_s']}", flush=True)

    # ---- summary (median per cell) ----
    cell_meta: dict[str, dict] = {}
    for c in cases:
        meta = cell_meta.setdefault(c["cell"], {
            "group": c["group"], "task": c["task"], "target_tokens": c["expected_n"], "npredict": c["npredict"],
        })
        if c.get("label"):
            meta["label"] = c["label"]
        if c.get("expected_code"):
            meta["expected_code"] = c["expected_code"]

    cells: dict[str, dict] = {}
    print(f"\n{TAG} [{SUITE}]: tokens/s, median of {REPEATS} trial(s)", flush=True)
    w = max(22, max(len(k) for k in cell_meta))
    print(f"{'cell':>{w}}  {'prefill':>9} {'min':>8} {'max':>8}   {'decode':>8} {'min':>8} {'max':>8}   "
          f"{'draft_acc':>9} {'ttft_s':>7} {'vram_GiB':>8}", flush=True)
    for key, meta in cell_meta.items():
        ts = [r for r in rows if r.get("cell") == key and r.get("prefill_tps") is not None]
        if not ts:
            continue
        pp = [r["prefill_tps"] for r in ts]
        dec = [r["decode_tps"] for r in ts if r.get("decode_tps") is not None]
        acc = [r["draft_accept_rate"] for r in ts if r.get("draft_accept_rate") is not None]
        ttft = [r["ttft_s"] for r in ts if r.get("ttft_s") is not None]
        steps = [r["decode_tps_true_model_steps"] for r in ts if r.get("decode_tps_true_model_steps") is not None]
        cell = {
            "group": meta["group"], "task": meta["task"], "target_tokens": meta["target_tokens"],
            "npredict": meta["npredict"],
            **({"label": meta["label"]} if "label" in meta else {}),
            **({"expected_code": meta["expected_code"]} if "expected_code" in meta else {}),
            "prefill_tps_median": round(statistics.median(pp), 1),
            "prefill_tps_min": round(min(pp), 1),
            "prefill_tps_max": round(max(pp), 1),
            "decode_tps_median": round(statistics.median(dec), 2) if dec else None,
            "decode_tps_min": round(min(dec), 2) if dec else None,
            "decode_tps_max": round(max(dec), 2) if dec else None,
            "decode_tps_true_steps_median": round(statistics.median(steps), 2) if steps else None,
            "draft_accept_rate_median": round(statistics.median(acc), 4) if acc else None,
            "ttft_s_median": round(statistics.median(ttft), 3) if ttft else None,
            "vram_peak_gib_max": round(max(r["vram_peak_bytes"] for r in ts) / 2 ** 30, 2) if ts else None,
            "vram_total_gib": round(max(r["vram_total_bytes"] for r in ts) / 2 ** 30, 2) if ts else None,
            "mem_available_min_gib": round(min((r["mem_available_min_bytes"] for r in ts
                                                if r.get("mem_available_min_bytes")), default=0) / 2 ** 30, 2) or None,
            "n_requests": len(ts),
            "passed_requests": sum(1 for r in ts if r.get("passed")),
        }
        cells[key] = cell
        print(f"{key:>{w}}  {cell['prefill_tps_median']:9.1f} {cell['prefill_tps_min']:8.1f} {cell['prefill_tps_max']:8.1f}   "
              f"{(cell['decode_tps_median'] or 0):8.2f} {(cell['decode_tps_min'] or 0):8.2f} {(cell['decode_tps_max'] or 0):8.2f}   "
              f"{(100 * (cell['draft_accept_rate_median'] or 0)):8.1f}% {(cell['ttft_s_median'] or 0):7.2f} "
              f"{(cell['vram_peak_gib_max'] or 0):8.2f}", flush=True)

    summary = {
        "tag": TAG, "suite": SUITE, "when": time.strftime("%Y-%m-%d %H:%M:%S"), "url": BASE,
        "model": model, "cfg": str(cfg_path),
        "health": health,
        "lengths": LENGTHS if SUITE == "audit" else [t for _, t in REF_NIAH],
        "repeats": REPEATS, "n_predict": NPREDICT,
        "cells": cells, "failed": failed,
        "passed": (not failed) and len(rows) == len(cases),
        "rows": len(rows),
    }
    if SUITE == "ref440257":
        summary["reference"] = "ModelScope 440257 (task categories reproduced; NIAH lengths 3090/12298/24574)"
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nsummary -> {OUT / 'summary.json'}", flush=True)
    if summary["passed"]:
        check_desc = "3 codes retrieved" if SUITE == "audit" else "checks/retrieval"
        print(f"all {len(rows)} requests passed (exact input, {NPREDICT} output, {check_desc}, cache_n == 0)", flush=True)
        return 0
    print(f"FAILED: {failed}", flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
