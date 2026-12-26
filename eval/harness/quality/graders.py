"""Deterministic graders for the quality suite (SPEC §6.7).

Every grader is a pure function of the response text plus the task's expected
value(s). No LLM judge, no external data, no randomness: the same response text
always grades the same way. A check is represented internally as a dict
``{"id": str, "expected": <json-serialisable>, "test": callable(text)->bool}``;
:func:`grade_case` evaluates the ``test`` callables and returns only the
schema-serialisable ``{"id", "expected"?, "passed"}`` rows written to
requests.jsonl (the callable is never serialised).
"""
from __future__ import annotations

import json
import re

# CJK Unified Ideographs (basic block) -- the range used for Chinese word counting.
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_ASCII_LETTER_RE = re.compile(r"[A-Za-z]")
# "答案：<value>" / "答案: <value>" -- captured per line, last occurrence wins.
_ANSWER_RE = re.compile(r"答案\s*[:：]\s*(.+)")
_INT_RE = re.compile(r"-?\d+")


# --------------------------------------------------------------------------- text stats
def cjk_count(text: str) -> int:
    """Number of CJK ideographs in ``text``."""
    return len(_CJK_RE.findall(text))


def ascii_letter_count(text: str) -> int:
    """Number of ASCII letters in ``text``."""
    return len(_ASCII_LETTER_RE.findall(text))


def word_count_en(text: str) -> int:
    """Whitespace-delimited token count (English word-count proxy)."""
    return len(text.split())


# --------------------------------------------------------------------------- extraction helpers
def extract_answer(text: str):
    """Value after the last ``答案：``/``答案:`` marker on its line, stripped.

    Returns ``None`` when no marker is present. ``(.+)`` is per-line, so only the
    remainder of the matched line is captured.
    """
    matches = _ANSWER_RE.findall(text)
    if not matches:
        return None
    return matches[-1].strip()


def extract_int(text):
    """First (optionally negative) integer in ``text``, or ``None``."""
    if text is None:
        return None
    match = _INT_RE.search(text)
    return int(match.group(0)) if match else None


def normalize_date(value):
    """Normalise an accepted date spelling to ``YYYY-MM-DD``.

    Accepts ``YYYY-MM-DD``, ``YYYY/MM/DD`` and ``YYYY年MM月DD日``. Unrecognised
    input is returned stripped and unchanged so the comparison simply fails.
    """
    if value is None:
        return None
    text = str(value).strip()
    match = re.match(r"^(\d{4})[-/](\d{1,2})[-/](\d{1,2})$", text)
    if not match:
        match = re.match(r"^(\d{4})年(\d{1,2})月(\d{1,2})日$", text)
    if not match:
        return text
    year, month, day = (int(part) for part in match.groups())
    return f"{year:04d}-{month:02d}-{day:02d}"


def extract_json_object(text: str):
    """Parse the first balanced ``{...}`` object in ``text``, or ``None``.

    String-aware and escape-aware so braces inside JSON string literals do not
    confuse the scan. Only the first top-level balanced object is considered.
    """
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:index + 1])
                except ValueError:
                    return None
    return None


_JSON_TYPE_CHECKS = {
    "string": lambda value: isinstance(value, str),
    "integer": lambda value: isinstance(value, int) and not isinstance(value, bool),
    "array": lambda value: isinstance(value, list),
    "boolean": lambda value: isinstance(value, bool),
}


# --------------------------------------------------------------------------- check builders
# Each builder returns an internal check dict. ``test`` is invoked with the raw
# response text and must return a bool. ``expected`` is what lands in the result
# row (kept small and JSON-serialisable on purpose).

def check_word_count_en(expected: int, tolerance: int = 0) -> dict:
    """Word count within ``±tolerance`` of ``expected`` (0 = exact).

    ``tolerance`` exists because word-count tasks sit on a knife edge: a model
    that answers "The quick brown fox jumps over the lazy dog today." for a
    12-word target is one word short through ordinary generation drift, not
    through a different counting convention. ``tolerance=1`` absorbs the
    off-by-one class without turning the check into "roughly some words";
    larger tolerances should be justified per case. The observed count is not
    serialised (schema keeps ``expected`` scalar) but shows up in the run's
    ``cases[].params.tolerance`` for audit.
    """
    if tolerance < 0:
        raise ValueError("tolerance must be >= 0")

    def test(text: str) -> bool:
        return abs(word_count_en(text) - expected) <= tolerance

    return {"id": "word_count_en", "expected": expected, "test": test}


def check_word_count_zh(expected: int, tolerance: int = 0) -> dict:
    """CJK ideograph count within ``±tolerance`` of ``expected`` (0 = exact).

    Same rationale as :func:`check_word_count_en`; Chinese responses miss by a
    character or two (e.g. 21 for a 20-character target) far more often than
    they miss by a phrase.
    """
    if tolerance < 0:
        raise ValueError("tolerance must be >= 0")

    def test(text: str) -> bool:
        return abs(cjk_count(text) - expected) <= tolerance

    return {"id": "word_count_zh", "expected": expected, "test": test}


def check_keyword_in(expected: list) -> dict:
    wanted = [str(word).lower() for word in expected]

    def test(text: str) -> bool:
        lowered = text.lower()
        return all(word in lowered for word in wanted)

    return {"id": "keyword_in", "expected": list(expected), "test": test}


def check_keyword_not(expected: list) -> dict:
    banned = [str(word).lower() for word in expected]

    def test(text: str) -> bool:
        lowered = text.lower()
        return not any(word in lowered for word in banned)

    return {"id": "keyword_not", "expected": list(expected), "test": test}


def check_language_en() -> dict:
    def test(text: str) -> bool:
        return ascii_letter_count(text) >= 1 and cjk_count(text) == 0

    return {"id": "language_en", "expected": "en", "test": test}


def check_language_zh() -> dict:
    def test(text: str) -> bool:
        return cjk_count(text) >= 1 and ascii_letter_count(text) == 0

    return {"id": "language_zh", "expected": "zh", "test": test}


def check_json_keys(expected: dict) -> dict:
    def test(text: str) -> bool:
        obj = extract_json_object(text)
        if not isinstance(obj, dict):
            return False
        for key, type_name in expected.items():
            if key not in obj:
                return False
            checker = _JSON_TYPE_CHECKS.get(type_name)
            if checker is None or not checker(obj[key]):
                return False
        return True

    return {"id": "json_keys", "expected": dict(expected), "test": test}


def check_starts_with(expected: str) -> dict:
    return {"id": "starts_with", "expected": expected,
            "test": lambda text: text.strip().startswith(expected)}


def check_answer_token(expected: str) -> dict:
    """Exact match of the ``答案：`` value after stripping whitespace."""
    def test(text: str) -> bool:
        return extract_answer(text) == expected

    return {"id": "answer", "expected": expected, "test": test}


def check_answer_int(expected: int) -> dict:
    """First integer on the ``答案：`` line equals ``expected``."""
    def test(text: str) -> bool:
        return extract_int(extract_answer(text)) == expected

    return {"id": "answer", "expected": expected, "test": test}


def check_answer_date(expected: str) -> dict:
    """``答案：`` value normalises to the same ``YYYY-MM-DD`` as ``expected``."""
    target = normalize_date(expected)

    def test(text: str) -> bool:
        return normalize_date(extract_answer(text)) == target

    return {"id": "answer", "expected": expected, "test": test}


def check_answer_one_of(expected: list) -> dict:
    """``答案：`` value equals one of ``expected`` (exact, after strip)."""
    allowed = [str(item) for item in expected]

    def test(text: str) -> bool:
        return extract_answer(text) in allowed

    return {"id": "answer", "expected": list(expected), "test": test}


# --------------------------------------------------------------------------- dispatch
def grade_case(text: str, spec: list) -> list:
    """Evaluate ``spec`` against ``text``; return schema-safe check rows.

    Each row is ``{"id", "passed"}`` plus ``"expected"`` when the check carries
    one. The internal ``test`` callable is never included.
    """
    body = text if isinstance(text, str) else ""
    rows: list[dict] = []
    for check in spec:
        row = {"id": check["id"], "passed": bool(check["test"](body))}
        if "expected" in check:
            row["expected"] = check["expected"]
        rows.append(row)
    return rows