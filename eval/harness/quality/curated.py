"""Curated deterministic task bank for the quality suite (SPEC §6.7), tasks T1-T3.

Three families of self-authored tasks, each with a deterministic grader and a
golden response that satisfies every constraint (used by tests and by the
end-to-end fake server):

  * T1 ``instruction`` (20 cases) -- hard output constraints (word count, keyword
    present/absent, language, JSON key types, required prefix). Fixed prompts.
  * T2 ``extract`` (12 cases) -- 3 record templates x 4 fields; a seeded record is
    shown and one field is asked for, graded per field type (token/int/date).
  * T3 ``math`` (16 cases) -- 4 arithmetic families x 4 seeded instances; the model
    must reason and end with ``答案：<number>``.

T4 (long-context) lives in :mod:`quality.longctx`. Every case is exposed through a
``make(seed)`` callable returning ``{"prompt", "spec", "response"}``; ``seed`` only
matters for seeded families (T2/T3) and is ignored for fixed ones (T1).
"""
from __future__ import annotations

import random

from . import graders as g

# Per-task output budget (upper bound on generated tokens; early EOS is allowed).
NPREDICT = {"instruction": 256, "extract": 128, "math": 256, "longctx": 128}

# Word-count tolerance (SPEC §6.7): ±1 word/character.
#
# Rationale from 2026-12-25 measurements on three engines: real responses miss
# an exact target by one unit through ordinary drift ("... the lazy dog today."
# = 10 words for a 12-word target), while misses of 2-6 units are genuine
# counting failures and must keep failing. ±1 is therefore the largest
# tolerance that still distinguishes "counting is fine, wording drifted" from
# "cannot count"; anything larger would mask the capability signal.
WC_TOLERANCE = 1


# --------------------------------------------------------------------------- T1 instruction
# Each entry: (case_id, family, prompt, spec_builder, golden_response).
_T1_JSON_KEYSETS = (
    {"alpha": "string", "beta": "integer", "gamma": "array", "delta": "boolean"},
    {"red": "string", "green": "integer", "blue": "array", "yellow": "boolean"},
    {"x": "string", "y": "integer", "z": "array", "w": "boolean"},
    {"one": "string", "two": "integer", "three": "array", "four": "boolean"},
)

_T1_JSON_RESPONSES = (
    '{"alpha": "hi", "beta": 5, "gamma": [1, 2], "delta": true}',
    '{"red": "stop", "green": 7, "blue": ["a"], "yellow": false}',
    '{"x": "3.5", "y": 9, "z": [], "w": true}',
    '{"one": "", "two": 0, "three": [true], "four": false}',
)


def _t1_cases() -> list[dict]:
    cases: list[dict] = []

    def add(case_id: str, family: str, prompt: str, spec: list, response: str,
            seeded: bool = False, tolerance: int | None = None) -> None:
        case = {
            "id": case_id, "task": "instruction", "family": family,
            "npredict": NPREDICT["instruction"], "seeded": seeded,
            "make": lambda seed, p=prompt, s=spec, r=response: {"prompt": p, "spec": s, "response": r},
        }
        if tolerance is not None:
            case["tolerance"] = tolerance
        cases.append(case)

    # word count, English (whitespace tokens)
    #
    # seeded=True so each trial draws a distinct sampling seed: at temperature 0
    # these families still vary across runs (measured 0-, 2- and 6-unit misses
    # for the same prompt), so a single sample cannot tell "cannot count" from
    # "drifted once". Run quality with repeats>=3 to read a rate per case.
    for n in (8, 12, 16, 20):
        add(
            f"instr-wc-en-{n}", "wc-en",
            f"Write an English response that contains exactly {n} words. "
            "Use only those words and nothing else.",
            [g.check_word_count_en(n, tolerance=WC_TOLERANCE)],
            " ".join(f"w{i + 1}" for i in range(n)),
            seeded=True, tolerance=WC_TOLERANCE,
        )
    # word count, Chinese (CJK ideographs)
    for n in (10, 15, 20):
        base = "一二三四五六七八九十"
        add(
            f"instr-wc-zh-{n}", "wc-zh",
            f"Write a Chinese response that contains exactly {n} Chinese characters. "
            "Use only those characters and no punctuation.",
            [g.check_word_count_zh(n, tolerance=WC_TOLERANCE)],
            (base * (n // len(base))) + base[: n % len(base)],
            seeded=True, tolerance=WC_TOLERANCE,
        )
    # keyword must appear
    for slug, word, prompt in (
        ("umbrella", "umbrella", "Write a short English sentence that includes the word 'umbrella'."),
        ("banana", "香蕉", "写一个简短的中文句子，句子中必须包含词语「香蕉」。"),
        ("schedule", "schedule", "Write a short English sentence that includes the word 'schedule'."),
    ):
        add(
            f"instr-kw-in-{slug}", "kw-in", prompt,
            [g.check_keyword_in([word])],
            {
                "umbrella": "I always carry an umbrella when it rains.",
                "banana": "我最喜欢吃香蕉，尤其是夏天的时候。",
                "schedule": "Please check the schedule before you leave.",
            }[slug],
        )
    # keyword must not appear
    for slug, word, prompt in (
        ("bitter", "bitter", "Write a short English sentence about drinking coffee that does NOT use the word 'bitter'."),
        ("cold", "寒冷", "写一个描述冬天的中文句子，句子中不能出现词语「寒冷」。"),
    ):
        add(
            f"instr-kw-not-{slug}", "kw-not", prompt,
            [g.check_keyword_not([word])],
            {
                "bitter": "I take my coffee with milk and a spoon of sugar.",
                "cold": "冬天到了，大家都穿上了厚厚的羽绒服。",
            }[slug],
        )
    # language only
    add(
        "instr-lang-en", "lang",
        "Write a short response entirely in English. Do not use any Chinese characters.",
        [g.check_language_en()],
        "Hello, this is an English response.",
    )
    add(
        "instr-lang-zh", "lang",
        "用中文写一个简短的回复，不要使用任何英文字母。",
        [g.check_language_zh()],
        "你好，这是一段中文回复。",
    )
    # JSON object with typed keys (structure only, values unchecked)
    for index, (keyset, response) in enumerate(zip(_T1_JSON_KEYSETS, _T1_JSON_RESPONSES), start=1):
        requirement = "、".join(f"'{key}'（{kind}）" for key, kind in keyset.items())
        add(
            f"instr-json-{index}", "json",
            f"Return a single JSON object with exactly these keys: {requirement}. "
            "Output only the JSON object and nothing else.",
            [g.check_json_keys(keyset)],
            response,
        )
    # required prefix (case-sensitive, after strip)
    for slug, prefix in (("spring", "春天来了"), ("ocean", "Ocean")):
        add(
            f"instr-starts-{slug}", "starts",
            f"Begin your response with the exact string '{prefix}', then you may continue.",
            [g.check_starts_with(prefix)],
            {
                "spring": "春天来了，万物复苏，到处都充满了生机。",
                "ocean": "Ocean waves are powerful and the horizon is wide.",
            }[slug],
        )
    return cases


# --------------------------------------------------------------------------- T2 extract
# field type -> grader builder
_T2_GRADERS = {
    "token": g.check_answer_token,
    "int": g.check_answer_int,
    "date": g.check_answer_date,
}

T2_FAMILIES = {
    "order": {
        "title": "订单记录",
        "question": "这笔订单记录中",
        "fields": {
            "order_id": {"label": "订单编号", "type": "token",
                         "pool": ["ORD-1001", "ORD-2047", "ORD-3355", "ORD-4096"]},
            "customer": {"label": "客户", "type": "token",
                         "pool": ["Alice Wang", "Bob Li", "Carol Chen", "Dave Zhao"]},
            "date": {"label": "日期", "type": "date",
                     "pool": ["2026-03-15", "2026-07-02", "2026-11-20", "2027-01-08"]},
            "amount": {"label": "金额", "type": "int",
                       "pool": [42, 17, 128, 256]},
        },
    },
    "inventory": {
        "title": "库存记录",
        "question": "这条库存记录中",
        "fields": {
            "quantity": {"label": "数量", "type": "int",
                         "pool": [5, 12, 30, 64]},
            "warehouse": {"label": "仓库", "type": "token",
                          "pool": ["cedar", "birch", "maple", "aspen"]},
            "shelf": {"label": "货架", "type": "token",
                      "pool": ["A1", "B2", "C3", "D4"]},
            "item": {"label": "货物", "type": "token",
                     "pool": ["widget", "gadget", "sprocket", "flange"]},
        },
    },
    "schedule": {
        "title": "日程记录",
        "question": "这条日程记录中",
        "fields": {
            "time": {"label": "时间", "type": "token",
                     "pool": ["09:30", "14:00", "18:45", "21:15"]},
            "location": {"label": "地点", "type": "token",
                         "pool": ["room-alpha", "hall-beta", "lab-gamma", "depot-delta"]},
            "organizer": {"label": "组织者", "type": "token",
                          "pool": ["team-north", "team-south", "team-east", "team-west"]},
            "duration": {"label": "时长（分钟）", "type": "int",
                         "pool": [30, 45, 60, 90]},
        },
    },
}


def _t2_make(family: str, field: str):
    meta = T2_FAMILIES[family]
    fields = meta["fields"]
    field_meta = fields[field]
    pool_size = len(next(iter(fields.values()))["pool"])

    def make(seed: int) -> dict:
        rnd = random.Random(int(seed))
        index = rnd.randrange(pool_size)
        record = {name: info["pool"][index] for name, info in fields.items()}
        expected = record[field]
        lines = [meta["title"] + "："]
        for name, info in fields.items():
            lines.append(f"- {name}（{info['label']}）: {record[name]}")
        record_block = "\n".join(lines)
        prompt = (
            f"{record_block}\n\n"
            f"问题：{meta['question']} {field}（{field_meta['label']}）字段的值是什么？\n"
            "请在最后一行以「答案：<值>」的格式给出。"
        )
        grader = _T2_GRADERS[field_meta["type"]]
        spec = [grader(expected)]
        response = f"根据记录，该字段的值是。答案：{expected}"
        return {"prompt": prompt, "spec": spec, "response": response}

    return make


def _t2_cases() -> list[dict]:
    cases: list[dict] = []
    for family, meta in T2_FAMILIES.items():
        for field in meta["fields"]:
            cases.append({
                "id": f"extract-{family}-{field}",
                "task": "extract", "family": family,
                "npredict": NPREDICT["extract"], "seeded": True,
                "make": _t2_make(family, field),
            })
    return cases


# --------------------------------------------------------------------------- T3 math
_T3_FAMILIES = ("linear", "rate", "percent", "stock")


def _t3_instance(family: str, seed: int) -> tuple[str, int]:
    rnd = random.Random(int(seed))
    if family == "linear":
        a = rnd.choice([2, 3, 4, 5])
        x = rnd.randrange(2, 20)
        b = rnd.randrange(1, 10)
        c = a * x + b
        return f"已知 {a}x + {b} = {c}，求 x 的值。", x
    if family == "rate":
        v = rnd.choice([40, 50, 60, 80])
        t = rnd.randrange(2, 8)
        return f"一辆车以每小时 {v} 公里的速度行驶了 {t} 小时，一共行驶了多少公里？", v * t
    if family == "percent":
        p = rnd.choice([10, 20, 25, 50])
        a = rnd.randrange(2, 20)
        m = a * 100 // p  # guaranteed integer because 100 % p == 0 for these p
        return f"{m} 的 {p}% 是多少？", a
    if family == "stock":
        a = rnd.randrange(20, 60)
        b = rnd.randrange(10, 40)
        c = rnd.randrange(5, a + b)  # keeps a + b - c positive
        return (f"仓库原有 {a} 件货物，又进货 {b} 件，卖出了 {c} 件，"
                f"现在仓库里有多少件货物？"), a + b - c
    raise ValueError(f"unknown math family: {family!r}")


def _t3_make(family: str):
    def make(seed: int) -> dict:
        problem, answer = _t3_instance(family, seed)
        prompt = (f"{problem}\n"
                  "请逐步推理，然后在最后一行以「答案：<数字>」的格式给出最终答案。")
        spec = [g.check_answer_int(answer)]
        response = f"先列出算式再逐步计算，可以得到结果。答案：{answer}"
        return {"prompt": prompt, "spec": spec, "response": response}

    return make


def _t3_cases() -> list[dict]:
    cases: list[dict] = []
    for family in _T3_FAMILIES:
        for index in range(4):
            cases.append({
                "id": f"math-{family}-{index + 1}",
                "task": "math", "family": family,
                "npredict": NPREDICT["math"], "seeded": True,
                "make": _t3_make(family),
            })
    return cases


# --------------------------------------------------------------------------- assembly
def curated_cases() -> list[dict]:
    """All non-long-context quality cases in catalogue order (T1 -> T2 -> T3)."""
    return _t1_cases() + _t2_cases() + _t3_cases()