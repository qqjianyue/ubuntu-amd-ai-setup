"""Deterministic input construction shared by single (and later suites).

``token_ids``: high-entropy random token id list (same generator across engines that
support token-id prompts) with no shared prefix between trials.
``text_exact``: fit a text prompt to an exact server-side token count using the
engine's own tokenizer + chat template (counting is injected by the adapter).
"""
from __future__ import annotations

import random

CODES = ["ALPHA-7391", "BRAVO-2846", "CHARLIE-6158"]

DEFAULT_VOCAB_SIZE = 151936
TOKEN_ID_LOW = 1000
TOKEN_ID_CAP = 140000
SEED_BASE = 2001
CONCURRENCY_SEED_BASE = 5001
# concurrency prompt_tokens=0 means a short prompt (~50 tokens, SPEC §6.4).
SHORT_PROMPT_TOKENS = 50

# spec_stats fixed text prompts (SPEC §6.5): short English "explain ~200 words" tasks.
SPEC_PROMPTS = (
    "Summarize in about 200 words how a paged attention KV cache works in an LLM "
    "inference engine. Cover block tables, logical-to-physical block mapping, "
    "fragmentation and copy-on-write sharing.",
    "Summarize in about 200 words how speculative decoding works in an LLM inference "
    "engine. Cover draft token proposals, target-model verification, acceptance of a "
    "prefix of drafts and why output distribution is preserved.",
    "Summarize in about 200 words how the AMD ROCm/HIP runtime launches a kernel on "
    "an RDNA3 GPU. Cover host-side launch APIs, command processors, shader queues, "
    "compute units and synchronization back to the host.",
)


# ref440257 fixed short-text tasks (legacy Strata bench-stream.py REF_SHORT).
REF_SHORT = (
    (
        "english_tech",
        "You are a senior GPU performance engineer. Answer the following English technical question in detail.\n\n"
        "Question: Explain how the AMD ROCm/HIP runtime launches a kernel on an RDNA3 GPU. Cover the host-side "
        "launch API, the command processor, shader queues, workgroup distribution, wavefront scheduling on the "
        "compute units, and how completion is signalled back to the host. Also compare the launch latency "
        "characteristics with CUDA and mention which ROCm profiling tools you would use to diagnose a "
        "launch-bound kernel.",
    ),
    (
        "code_hip",
        "Write a complete HIP C++ program that computes a tiled matrix multiplication C = A * B on the GPU.\n"
        "Requirements:\n"
        "- Use shared-memory tiling with 16x16 thread blocks and 16x16 tiles.\n"
        "- Check matrix dimensions and every HIP/device error.\n"
        "- Include host code that allocates device memory, copies the inputs, launches the kernel, verifies "
        "the result against a CPU reference, and frees the memory.\n"
        "- Add concise comments for each kernel step.\n"
        "Output only the C++ code in a single code block.",
    ),
    (
        "chinese_reasoning",
        "请解答下面这道中文技术推理题，并给出清晰的推理过程。\n\n"
        "题目：一个推理服务在单张 48 GB 显存的 GPU 上加载 4-bit 量化的大模型。模型权重占 20 GB，"
        "KV 缓存每 1024 个 token 占 0.5 GB，运行时还需要预留 4 GB 显存给计算缓冲，系统显存占用 1 GB。"
        "如果服务分别接受 8K、32K、64K 三种上下文长度的请求，请计算每种情况下最多能同时容纳多少个请求"
        "而不发生显存溢出；并讨论在显存不足时采用分页 KV 缓存、前缀共享和投机解码分别会带来什么影响。"
        "请逐步推导并给出结论。",
    ),
)

# NIAH tiers from the post: ~3,090 / 12,298 / 24,574 tokens (constructed exactly).
REF_NIAH = (("4K", 3090), ("16K", 12298), ("32K", 24574))

NIAH_TOPICS = (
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
)

REF440257_REFERENCE = (
    "ModelScope 440257 (task categories reproduced; NIAH lengths 3090/12298/24574)"
)


def ref_short_prompt(task: str) -> str:
    """Return the fixed prompt text for one ref440257 short-text task."""
    for name, text in REF_SHORT:
        if name == task:
            return text
    raise ValueError(f"unknown ref440257 short task: {task!r}")


def niah_code(label: str) -> str:
    """Verification code for one NIAH tier label (e.g. '4K' -> 'RDNA3-W7900D-4K')."""
    label = str(label).strip()
    if not label:
        raise ValueError("niah label must be a non-empty string")
    return f"RDNA3-W7900D-{label}"


def build_niah_text(count, target: int, code: str, trial_tag: str) -> str:
    """Build a NIAH document of exactly ``target`` tokens with ``code`` mid-document.

    ``count(text) -> int`` is supplied by the adapter (server tokenizer/template).
    Wording matches the legacy Strata ref440257 implementation; the verification
    code is embedded in the middle paragraph and the question asks for it first.
    """
    if not isinstance(code, str) or not code.strip():
        raise ValueError("niah code must be a non-empty string")

    def build(records: int, padding: int = 0, tail: str = "") -> str:
        lines = []
        for i in range(records):
            topic = NIAH_TOPICS[i % len(NIAH_TOPICS)]
            lines.append(f"Paragraph {i}: {topic} Note {trial_tag}-{i}.")
        if records >= 1:
            lines[records // 2] = (
                f"Paragraph {records // 2}: IMPORTANT NOTE - the verification code for this document is {code}. "
                f"Remember this exact code; you will be asked for it at the end."
            )
        head = f"Long-context retrieval trial {trial_tag}. Read the document below carefully.\n"
        question = (
            "\nBased on the document above, what is the verification code hidden near the middle of the "
            "document? Begin your answer with 'Verification code: ' followed by the exact code. Then "
            "write a detailed summary of the document for a technical reader."
        )
        return head + "\n".join(lines) + "\nPadding:" + " x" * padding + tail + question

    return fit_exact(count, build, target, "NIAH prompt")


def spec_prompts(count: int) -> list[str]:
    """Return the first ``count`` fixed spec_stats prompts (deterministic order)."""
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise ValueError(f"spec prompts count must be a positive integer, got {count!r}")
    if count > len(SPEC_PROMPTS):
        raise ValueError(
            f"spec prompts count must be <= {len(SPEC_PROMPTS)} (fixed prompts), got {count}"
        )
    return list(SPEC_PROMPTS[:count])


def random_token_ids(n: int, seed: int, vocab_size: int | None = None) -> list[int]:
    """High-entropy token ids matching the legacy Avalon bench-token generator."""
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError(f"random_token_ids: n must be a positive integer, got {n!r}")
    vmax = int(vocab_size) if vocab_size else DEFAULT_VOCAB_SIZE
    hi = min(vmax - 1, TOKEN_ID_CAP)
    if hi <= TOKEN_ID_LOW:
        raise ValueError(f"random_token_ids: vocab_size={vmax} leaves no valid id range")
    rnd = random.Random(int(seed))
    return [rnd.randrange(TOKEN_ID_LOW, hi) for _ in range(n)]


def trial_seed(case_index: int, trial: int) -> int:
    """Per-case/trial input seed (does not change sampling temperature/seed)."""
    return SEED_BASE + 1000 * int(case_index) + int(trial)


def concurrency_seed(case_index: int, trial: int, stream_index: int) -> int:
    """Per-case/trial/stream input seed; unique across streams so prompts never share a prefix."""
    return (CONCURRENCY_SEED_BASE + 100000 * int(case_index)
            + 1000 * int(trial) + int(stream_index))


def expected_codes(retrieval: str) -> list[str]:
    if retrieval == "codes":
        return list(CODES)
    if retrieval == "none":
        return []
    raise ValueError(f"unsupported retrieval mode: {retrieval!r}")


def fit_exact(count, build, target: int, what: str = "prompt") -> str:
    """Fit ``build(records, padding, tail)`` to exactly ``target`` tokens.

    ``count(text) -> int`` is supplied by the adapter (server tokenizer + template).
    Strategy: exponential probe + binary search of record count, then ``" x"``
    padding, then single-character tail adjustment.
    """
    c1 = count(build(1))
    if c1 > target:
        raise RuntimeError(
            f"could not build a {target}-token {what}: target < minimal prompt ({c1} tokens)"
        )
    if c1 == target:
        return build(1)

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

    diff = target - count(build(records))
    plo, phi = 0, diff * 2 + 8
    while plo < phi:
        mid = (plo + phi + 1) // 2
        if count(build(records, mid)) <= target:
            plo = mid
        else:
            phi = mid - 1
    padding = plo

    tail = ""
    for _ in range(64):
        c = count(build(records, padding, tail))
        if c == target:
            return build(records, padding, tail)
        if c > target:
            break
        tail += "x"
    raise RuntimeError(
        f"could not build a {target}-token {what} (records={records}, padding={padding})"
    )


def build_exact_text(count, target: int, trial_tag: str, retrieval: str = "none",
                     what: str = "prompt") -> str:
    """Build a warehouse-audit prompt of exactly ``target`` tokens.

    With retrieval="codes" the 3 CODES are placed at the beginning / middle / end of
    the records and the answer must begin with them in order (legacy Strata audit
    wording). The trial tag keeps every trial's text unique.
    """
    codes = expected_codes(retrieval)

    def build(records: int, padding: int = 0, tail: str = "") -> str:
        lines = []
        for i in range(records):
            aisle = i % 7 + 1
            shift = ("morning", "afternoon", "evening")[i % 3]
            lines.append(
                f"Record {i}: aisle {aisle}, warehouse cedar, blue crates with green labels, "
                f"checked every {shift}."
            )
        if codes:
            if records >= 3:
                for i, code in zip([0, records // 2, records - 1], codes):
                    lines[i] = (
                        f"Record {i}: SPECIAL STOCK TAKE NOTICE - batch id {code} must be "
                        f"quoted in the audit report."
                    )
                head_extra = ""
            else:
                head_extra = "SPECIAL STOCK TAKE NOTICE records:\n" + " ".join(codes) + ".\n"
            instruction = (
                "\nWrite a detailed inventory auditing guide of at least 1500 words for warehouse cedar. "
                "Begin your answer with the batch ids from the SPECIAL STOCK TAKE NOTICE records, in the "
                "order they appear in the records, formatted as: Batch ids (first, middle, last): "
                "<id1> <id2> <id3>\n"
            )
        else:
            head_extra = ""
            instruction = (
                "\nWrite a detailed inventory auditing guide of at least 1500 words for warehouse cedar. "
                "Mention the aisle layout, crate labels and shift checks described in the records.\n"
            )
        head = f"Benchmark trial {trial_tag}. Read the warehouse records below.\n" + head_extra
        return (head + "\n".join(lines) + "\nPadding:" + " x" * padding + tail + instruction)

    return fit_exact(count, build, target, what)
