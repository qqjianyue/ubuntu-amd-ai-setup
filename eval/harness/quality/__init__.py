"""Quality suite: self-authored deterministic task bank + graders (SPEC §6.7).

The bank is deliberately a Python module (not a JSON directory) because the SSH
upload tar only ships ``eval/harness/**/*.py`` + schemas + engine eval.json. Zero
external datasets, zero LLM judge: every task has a closed-form grader and a golden
response that satisfies it.

Public surface:
  * :data:`TASKS` / :data:`QUALITY_DATA_VERSION`
  * :func:`build_cases` -- catalogue in fixed order (instruction, extract, math,
    long-context), optionally restricted to a subset of tasks.
  * :func:`case_prompt` / :func:`example_response` -- prompt+spec and the golden
    response for a direct (non-long-context) case under a given seed.
  * :func:`grade_case` -- evaluate a spec against response text into check rows.
  * :mod:`quality.longctx` exposes ``QUALITY_LONGCTX`` (patchable tiers),
    ``t4_instance`` and ``longctx_cases`` for the long-context family.
"""
from __future__ import annotations

from . import graders  # noqa: F401  (re-exported for convenience)
from .curated import curated_cases
from .graders import grade_case
from .longctx import (  # noqa: F401
    QUALITY_LONGCTX,
    build_longctx_prompt,
    longctx_cases,
    t4_instance,
)

QUALITY_DATA_VERSION = "1.0.0"

# Catalogue order is fixed: instruction -> extract -> math -> long-context.
TASKS = ("instruction", "extract", "math", "longctx")


def build_cases(tasks=None) -> list[dict]:
    """Return quality cases in catalogue order, or a subset by task name.

    ``tasks=None`` selects every task. An explicit selection preserves catalogue
    order and rejects unknown or empty selections and duplicate case ids.
    """
    if tasks is None:
        selected = list(TASKS)
    else:
        selected = list(tasks)
        if not selected:
            raise ValueError("quality task selection is empty")
        unknown = [name for name in selected if name not in TASKS]
        if unknown:
            raise ValueError(f"unknown quality task(s): {unknown}")
    cases = [case for case in curated_cases() if case["task"] in selected]
    if "longctx" in selected:
        cases.extend(longctx_cases())
    ids = [case["id"] for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate quality case ids in catalogue")
    return cases


def case_prompt(case: dict, seed: int) -> tuple[str, list]:
    """Return ``(prompt, spec)`` for a direct case under ``seed``."""
    if case.get("kind") == "longctx":
        raise ValueError("long-context cases must be built via make_longctx")
    made = case["make"](seed)
    return made["prompt"], made["spec"]


def example_response(case: dict, seed: int) -> str:
    """Golden response for a direct case under ``seed`` (satisfies every check)."""
    if case.get("kind") == "longctx":
        raise ValueError("long-context responses must be built via make_longctx")
    return case["make"](seed)["response"]