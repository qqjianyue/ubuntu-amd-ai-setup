"""T4 long-context quality tasks (SPEC §6.7).

Four seeded question types x two context tiers. A fact (or facts) is embedded at a
known position inside an otherwise-filler document that :func:`prompts.fit_exact`
pads to an exact server-side token count; the question asks for the embedded fact
and a deterministic grader checks the ``答案：`` value.

``QUALITY_LONGCTX`` is a module-level constant so tests can shrink the tiers (the
targets must stay above the minimal single-record prompt that ``fit_exact`` builds
before it can pad). The runner reads the tiers through this module at call time.
"""
from __future__ import annotations

import random

from ..prompts import fit_exact
from . import graders as g
from .curated import NPREDICT

# (tier label, target tokens). Patched to small targets in offline tests.
QUALITY_LONGCTX = (("8k", 8192), ("32k", 24574))

_QUESTION_TYPES = ("detail", "multihop", "contradiction", "attribute")


def t4_instance(family: str, seed: int) -> dict:
    """Build the seeded facts / question / answer / spec for one T4 case."""
    rnd = random.Random(int(seed))
    if family == "detail":
        value = rnd.randrange(100, 1000)
        facts = [f"注意：本次审计确认的关键数字是 {value}。"]
        question = "文档中提到的关键数字是多少？"
        answer = value
        spec = [g.check_answer_int(value)]
    elif family == "multihop":
        a = rnd.randrange(10, 100)
        b = rnd.randrange(10, 100)
        facts = [f"第一段记录：数字 {a} 已被登记。", f"第二段记录：数字 {b} 已被登记。"]
        question = "文档中先后记录的两个数字之和是多少？"
        answer = a + b
        spec = [g.check_answer_int(a + b)]
    elif family == "contradiction":
        value = rnd.randrange(10, 100)
        consistent = rnd.random() < 0.5
        claim = value if consistent else value + rnd.choice([1, -1, 10])
        facts = [f"事实：仓库中货物的数量是 {value}。",
                 f"声明：仓库中货物的数量是 {claim}。"]
        question = "上面的「声明」与「事实」是否一致？"
        answer = "是" if consistent else "否"
        spec = [g.check_answer_one_of([answer])]
    elif family == "attribute":
        shelves = ["A1", "B2", "C3"]
        items = rnd.sample(["widget", "gadget", "sprocket", "flange"], 3)
        target_idx = rnd.randrange(len(shelves))
        facts = [f"货架 {shelves[i]} 上放着 {items[i]}。" for i in range(len(shelves))]
        question = f"货架 {shelves[target_idx]} 上放着什么货物？"
        answer = items[target_idx]
        spec = [g.check_answer_token(answer)]
    else:
        raise ValueError(f"unknown long-context question type: {family!r}")
    return {"family": family, "facts": facts, "question": question,
            "answer": answer, "spec": spec}


def _fact_positions(records: int, n_facts: int) -> list:
    """Distinct in-range paragraph indices for embedding facts (spread out)."""
    if records <= 0 or n_facts <= 0:
        return []
    candidates = [records // 4, records // 2, (3 * records) // 4]
    positions: list = []
    for candidate in candidates:
        candidate = max(0, min(records - 1, candidate))
        if candidate not in positions:
            positions.append(candidate)
    while len(positions) < n_facts:
        positions.append(len(positions) % records)
    return positions[:n_facts]


def build_longctx_prompt(count, instance: dict, target: int, trial_tag: str) -> str:
    """Fit a long-context document of exactly ``target`` tokens around ``instance``.

    ``count(text) -> int`` is supplied by the adapter (server tokenizer + template).
    """
    facts = instance["facts"]
    question = instance["question"]

    def build(records: int, padding: int = 0, tail: str = "") -> str:
        lines = []
        for i in range(records):
            lines.append(
                f"Paragraph {i}: general filler content for the long-context quality "
                f"trial. Note {trial_tag}-{i}."
            )
        for position, fact in zip(_fact_positions(records, len(facts)), facts):
            if 0 <= position < records:
                lines[position] = fact
        head = (f"Long-context quality trial {trial_tag}. "
                "Read the document below carefully.\n")
        return (head + "\n".join(lines) + "\nPadding:" + " x" * padding + tail
                + "\n" + question + "\n请在最后一行以「答案：<值>」的格式给出。")

    return fit_exact(count, build, target, "long-context quality prompt")


def make_longctx_case(family: str, target: int):
    """Return a ``make_longctx(seed, count, trial_tag)`` callable for one T4 case."""
    def make_longctx(seed: int, count, trial_tag: str) -> dict:
        instance = t4_instance(family, seed)
        prompt = build_longctx_prompt(count, instance, target, trial_tag)
        response = f"阅读文档后可以确定。答案：{instance['answer']}"
        return {"prompt": prompt, "spec": instance["spec"], "response": response}

    return make_longctx


def longctx_cases() -> list[dict]:
    """All T4 cases: 4 question types x 2 tiers, in catalogue order."""
    cases: list[dict] = []
    for family in _QUESTION_TYPES:
        for tier, target in QUALITY_LONGCTX:
            cases.append({
                "id": f"longctx-{family}-{tier}",
                "task": "longctx", "family": family,
                "npredict": NPREDICT["longctx"], "seeded": True,
                "kind": "longctx", "tier": tier, "target_tokens": target,
                "make_longctx": make_longctx_case(family, target),
            })
    return cases