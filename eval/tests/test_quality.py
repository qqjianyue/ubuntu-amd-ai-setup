"""Offline tests for the quality suite (SPEC §6.7).

Three layers, mirroring the repo's test style:

* unit -- graders, catalogue construction, config parsing, check evaluation;
* catalogue-level -- every direct golden response must satisfy its own spec;
* end-to-end mechanism -- the full runner against the offline fake server,
  asserting request shape (``ignore_eos=false``, per-task ``npredict``), row
  structure and schema validity. The fake server returns fixed text, so
  retrieval grading cannot pass there; end-to-end tests assert structure only
  and never ``checks.passed == True``.

Run from the repo root:
    python -m unittest discover -s eval/tests -t . -p "test_*.py" -v
"""
from __future__ import annotations

import copy
import json
import re
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.harness import schema_check  # noqa: E402
from eval.harness.adapters.base import SingleFacts  # noqa: E402
from eval.harness.adapters.llamacpp import LlamacppAdapter  # noqa: E402
from eval.harness.adapters.strata import StrataAdapter  # noqa: E402
from eval.harness.adapters.vllm import VllmAdapter  # noqa: E402
from eval.harness.engine_config import load_engine_config  # noqa: E402
from eval.harness.quality import (  # noqa: E402
    QUALITY_DATA_VERSION,
    TASKS,
    build_cases,
    case_prompt,
    example_response,
    grade_case,
)
from eval.harness.quality import curated as quality_curated  # noqa: E402
from eval.harness.quality import graders  # noqa: E402
from eval.harness.quality import longctx as quality_longctx  # noqa: E402
from eval.harness.result import write_result  # noqa: E402
from eval.harness.suites import quality as quality_suite  # noqa: E402
from eval.tests.test_single import (  # noqa: E402
    SingleFakeServerContext,
    fake_strata_encoder,
    make_single_state,
)

# Shrink the long-context tiers for offline tests. Targets must stay above the
# minimal single-record document build_longctx_prompt pads from.
SMALL_LONGCTX = (("8k", 800),)


def load_repo_config(engine: str) -> dict:
    return load_engine_config(REPO_ROOT / engine / "config" / "eval.json")


# =========================================================================== graders
class QualityGraderTests(unittest.TestCase):
    def test_text_stats(self):
        self.assertEqual(graders.cjk_count("你好world"), 2)
        self.assertEqual(graders.cjk_count("no cjk here"), 0)
        self.assertEqual(graders.ascii_letter_count("你好world123"), 5)
        self.assertEqual(graders.word_count_en("one two  three"), 3)
        self.assertEqual(graders.word_count_en(""), 0)

    def test_extract_answer(self):
        self.assertEqual(graders.extract_answer("blah\n答案：42"), "42")
        self.assertEqual(graders.extract_answer("答案:  hello "), "hello")
        # last marker on its line wins
        self.assertEqual(graders.extract_answer("答案：first\n答案：second"), "second")
        self.assertIsNone(graders.extract_answer("no marker here"))
        self.assertIsNone(graders.extract_answer(""))

    def test_extract_int(self):
        self.assertEqual(graders.extract_int("value is -17 ok"), -17)
        self.assertEqual(graders.extract_int("42"), 42)
        self.assertIsNone(graders.extract_int("none"))
        self.assertIsNone(graders.extract_int(None))

    def test_normalize_date(self):
        self.assertEqual(graders.normalize_date("2026-03-15"), "2026-03-15")
        self.assertEqual(graders.normalize_date("2026/3/5"), "2026-03-05")
        self.assertEqual(graders.normalize_date("2026年3月5日"), "2026-03-05")
        self.assertEqual(graders.normalize_date(" 2026-03-15 "), "2026-03-15")
        self.assertEqual(graders.normalize_date("garbage"), "garbage")
        self.assertIsNone(graders.normalize_date(None))

    def test_extract_json_object(self):
        self.assertEqual(graders.extract_json_object('prefix {"a": 1} suffix'), {"a": 1})
        self.assertEqual(graders.extract_json_object('{"a": {"b": 2}}'), {"a": {"b": 2}})
        # braces inside string literals do not confuse the scan
        self.assertEqual(graders.extract_json_object('{"a": "}{"}'), {"a": "}{"})
        self.assertIsNone(graders.extract_json_object("no braces"))
        self.assertIsNone(graders.extract_json_object("{unbalanced"))

    def test_word_count_checks(self):
        en = graders.check_word_count_en(3)
        self.assertEqual(en["id"], "word_count_en")
        self.assertEqual(en["expected"], 3)
        self.assertTrue(en["test"]("a b c"))
        self.assertFalse(en["test"]("a b"))
        zh = graders.check_word_count_zh(2)
        self.assertTrue(zh["test"]("你好"))
        self.assertFalse(zh["test"]("你好吗"))

    def test_word_count_tolerance(self):
        # tolerance=0 keeps the exact-match behaviour (default, backwards compatible)
        self.assertFalse(graders.check_word_count_en(4)["test"]("a b c"))
        self.assertFalse(graders.check_word_count_zh(3)["test"]("你好"))
        # tolerance=1 absorbs the off-by-one class in both directions
        en1 = graders.check_word_count_en(4, tolerance=1)
        self.assertTrue(en1["test"]("a b c"))
        self.assertTrue(en1["test"]("a b c d e"))
        self.assertFalse(en1["test"]("a b"))          # -2 still fails
        self.assertFalse(en1["test"]("a b c d e f"))  # +2 still fails
        zh1 = graders.check_word_count_zh(3, tolerance=1)
        self.assertTrue(zh1["test"]("你好"))
        self.assertTrue(zh1["test"]("你好吗们"))
        self.assertFalse(zh1["test"]("你"))
        # a negative tolerance is a programming error, not a silent pass
        with self.assertRaises(ValueError):
            graders.check_word_count_en(3, tolerance=-1)
        with self.assertRaises(ValueError):
            graders.check_word_count_zh(3, tolerance=-1)

    def test_keyword_checks(self):
        inn = graders.check_keyword_in(["umbrella", "sun"])
        self.assertTrue(inn["test"]("An umbrella in the sun."))
        self.assertFalse(inn["test"]("An umbrella."))
        self.assertTrue(inn["test"]("UMBRELLA and SUN"))  # case-insensitive
        notc = graders.check_keyword_not(["bitter"])
        self.assertTrue(notc["test"]("coffee with sugar"))
        self.assertFalse(notc["test"]("bitter coffee"))

    def test_language_checks(self):
        en = graders.check_language_en()
        self.assertTrue(en["test"]("hello world"))
        self.assertFalse(en["test"]("你好"))
        self.assertFalse(en["test"]("hello 你好"))
        zh = graders.check_language_zh()
        self.assertTrue(zh["test"]("你好世界"))
        self.assertFalse(zh["test"]("hello"))
        self.assertFalse(zh["test"]("你好 world"))

    def test_json_keys_check(self):
        check = graders.check_json_keys({"a": "string", "b": "integer"})
        self.assertTrue(check["test"]('{"a": "x", "b": 5}'))
        self.assertFalse(check["test"]('{"a": "x"}'))            # missing key
        self.assertFalse(check["test"]('{"a": "x", "b": "5"}'))   # wrong type
        self.assertFalse(check["test"]('{"a": "x", "b": true}'))  # bool is not integer
        self.assertFalse(check["test"]("not json"))

    def test_starts_with_check(self):
        check = graders.check_starts_with("春天来了")
        self.assertTrue(check["test"]("  春天来了，万物复苏"))
        self.assertFalse(check["test"]("今天春天来了"))

    def test_answer_checks(self):
        tok = graders.check_answer_token("ORD-1001")
        self.assertTrue(tok["test"]("根据记录。答案：ORD-1001"))
        self.assertFalse(tok["test"]("答案：ORD-2047"))
        inter = graders.check_answer_int(42)
        self.assertTrue(inter["test"]("计算得。答案：42"))
        self.assertFalse(inter["test"]("答案：43"))
        date = graders.check_answer_date("2026-03-15")
        self.assertTrue(date["test"]("答案：2026年3月15日"))  # normalised spelling
        self.assertTrue(date["test"]("答案：2026-03-15"))
        self.assertFalse(date["test"]("答案：2026-03-16"))
        one = graders.check_answer_one_of(["是", "否"])
        self.assertTrue(one["test"]("答案：是"))
        self.assertTrue(one["test"]("答案：否"))
        self.assertFalse(one["test"]("答案：可能"))

    def test_grade_case_returns_schema_safe_rows(self):
        spec = [graders.check_word_count_en(3), graders.check_language_en()]
        rows = grade_case("a b c", spec)
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertNotIn("test", row)          # callable never serialised
            self.assertIn("id", row)
            self.assertIn("passed", row)
            self.assertIsInstance(row["passed"], bool)
        self.assertTrue(rows[0]["passed"])
        self.assertTrue(rows[1]["passed"])
        self.assertEqual(rows[0]["expected"], 3)

    def test_grade_case_non_string_text(self):
        rows = grade_case(None, [graders.check_word_count_en(1)])
        self.assertFalse(rows[0]["passed"])


# =========================================================================== catalogue
class QualityCatalogueTests(unittest.TestCase):
    def test_module_constants(self):
        self.assertEqual(QUALITY_DATA_VERSION, "1.0.0")
        self.assertEqual(TASKS, ("instruction", "extract", "math", "longctx"))
        self.assertEqual(
            quality_curated.NPREDICT,
            {"instruction": 256, "extract": 128, "math": 256, "longctx": 128},
        )

    def test_full_catalogue_counts_and_grouped_order(self):
        cases = build_cases()
        self.assertEqual(len(cases), 56)
        tasks_seq = [case["task"] for case in cases]
        self.assertEqual(tasks_seq.count("instruction"), 20)
        self.assertEqual(tasks_seq.count("extract"), 12)
        self.assertEqual(tasks_seq.count("math"), 16)
        self.assertEqual(tasks_seq.count("longctx"), 8)
        grouped: list[str] = []
        for task in tasks_seq:
            if not grouped or grouped[-1] != task:
                grouped.append(task)
        self.assertEqual(grouped, ["instruction", "extract", "math", "longctx"])

    def test_case_ids_unique(self):
        ids = [case["id"] for case in build_cases()]
        self.assertEqual(len(ids), len(set(ids)))

    def test_build_cases_deterministic(self):
        self.assertEqual([c["id"] for c in build_cases()],
                         [c["id"] for c in build_cases()])

    def test_build_cases_subsets_preserve_catalogue_order(self):
        instr = build_cases(["instruction"])
        self.assertEqual(len(instr), 20)
        self.assertTrue(all(c["task"] == "instruction" for c in instr))
        # selection order does not matter; catalogue order wins
        two = build_cases(["math", "instruction"])
        self.assertEqual(len(two), 36)
        tasks_seq = [c["task"] for c in two]
        self.assertEqual(tasks_seq[:20], ["instruction"] * 20)
        self.assertEqual(tasks_seq[20:], ["math"] * 16)

    def test_build_cases_rejects_unknown_and_empty(self):
        with self.assertRaises(ValueError):
            build_cases(["bogus"])
        with self.assertRaises(ValueError):
            build_cases([])

    def test_t3_percent_family_divides_exactly(self):
        """SPEC §6.7 T3: percent cases only use p dividing 100, so m*p/100 is exact."""
        percent_cases = [c for c in build_cases()
                         if c["task"] == "math" and c["family"] == "percent"]
        self.assertEqual(len(percent_cases), 4)
        for case in percent_cases:
            for seed in (0, 7, 123):
                made = case["make"](seed)
                match = re.search(r"(\d+) 的 (\d+)% 是多少", made["prompt"])
                self.assertIsNotNone(match, case["id"])
                m, p = int(match.group(1)), int(match.group(2))
                self.assertIn(p, (10, 20, 25, 50))
                self.assertEqual((m * p) % 100, 0)
                self.assertEqual(made["spec"][0]["expected"], m * p // 100)

    def test_npredict_and_seeded_flags(self):
        by_task: dict[str, list] = {}
        for case in build_cases():
            by_task.setdefault(case["task"], []).append(case)
        for case in by_task["instruction"]:
            self.assertEqual(case["npredict"], 256)
            # word-count cases are multi-seeded (rate over repeats), the rest are
            # fixed-prompt single-sample
            is_wc = case["family"] in ("wc-en", "wc-zh")
            self.assertEqual(case["seeded"], is_wc, case["id"])
            if is_wc:
                self.assertGreaterEqual(case["tolerance"], 0)
        for case in by_task["extract"]:
            self.assertEqual(case["npredict"], 128)
            self.assertTrue(case["seeded"])
        for case in by_task["math"]:
            self.assertEqual(case["npredict"], 256)
            self.assertTrue(case["seeded"])
        for case in by_task["longctx"]:
            self.assertEqual(case["npredict"], 128)
            self.assertTrue(case["seeded"])
            self.assertEqual(case["kind"], "longctx")

    def test_direct_golden_responses_grade_clean(self):
        cases = build_cases(["instruction", "extract", "math"])
        self.assertEqual(len(cases), 48)
        for case in cases:
            for seed in (0, 42, 999):
                made = case["make"](seed)
                rows = grade_case(made["response"], made["spec"])
                self.assertTrue(rows, case["id"])
                self.assertTrue(
                    all(row["passed"] for row in rows),
                    f"{case['id']} seed={seed}: {rows}",
                )

    def test_case_prompt_and_example_response_api(self):
        case = build_cases(["instruction"])[0]
        prompt, spec = case_prompt(case, 0)
        self.assertIsInstance(prompt, str)
        self.assertTrue(prompt)
        self.assertIsInstance(spec, list)
        self.assertIsInstance(example_response(case, 0), str)
        # long-context cases must go through make_longctx, not the direct builders
        long_case = build_cases(["longctx"])[0]
        with self.assertRaises(ValueError):
            case_prompt(long_case, 0)
        with self.assertRaises(ValueError):
            example_response(long_case, 0)


# =========================================================================== long-context
class QualityLongctxTests(unittest.TestCase):
    def test_t4_instance_families(self):
        for family in ("detail", "multihop", "contradiction", "attribute"):
            inst = quality_longctx.t4_instance(family, 42)
            self.assertEqual(inst["family"], family)
            self.assertTrue(inst["facts"])
            self.assertTrue(inst["question"])
            self.assertTrue(inst["spec"])
        with self.assertRaises(ValueError):
            quality_longctx.t4_instance("bogus", 42)

    def test_patched_tiers_change_catalogue(self):
        with mock.patch.object(quality_longctx, "QUALITY_LONGCTX", SMALL_LONGCTX):
            cases = build_cases(["longctx"])
            self.assertEqual(len(cases), 4)  # 4 question types x 1 patched tier
            for case in cases:
                self.assertEqual(case["tier"], "8k")
                self.assertEqual(case["target_tokens"], 800)
        # unpatched default is the full 4 x 2 catalogue
        self.assertEqual(len(build_cases(["longctx"])), 8)

    def test_prompt_fits_exactly_and_embeds_facts(self):
        for family in ("detail", "multihop", "contradiction", "attribute"):
            inst = quality_longctx.t4_instance(family, 7)
            prompt = quality_longctx.build_longctx_prompt(
                lambda t: len(t), inst, 800, "tag-abc")
            self.assertEqual(len(prompt), 800)  # count == len, so exact fit is exact
            for fact in inst["facts"]:
                self.assertIn(fact, prompt)
            self.assertIn(inst["question"], prompt)

    def test_prompt_below_minimal_raises(self):
        inst = quality_longctx.t4_instance("detail", 7)
        with self.assertRaises(RuntimeError):
            quality_longctx.build_longctx_prompt(lambda t: len(t), inst, 10, "tag")

    def test_longctx_golden_response_grades(self):
        for family in ("detail", "multihop", "contradiction", "attribute"):
            inst = quality_longctx.t4_instance(family, 7)
            response = f"阅读文档后可以确定。答案：{inst['answer']}"
            rows = grade_case(response, inst["spec"])
            self.assertTrue(all(row["passed"] for row in rows), f"{family}: {rows}")

    def test_make_longctx_returns_prompt_spec_response(self):
        maker = quality_longctx.make_longctx_case("detail", 800)
        made = maker(42, lambda t: len(t), "tag-x")
        self.assertIn("prompt", made)
        self.assertIn("spec", made)
        self.assertIn("response", made)
        rows = grade_case(made["response"], made["spec"])
        self.assertTrue(all(row["passed"] for row in rows))


# =========================================================================== config parsing
class QualityConfigTests(unittest.TestCase):
    def _cfg(self, quality_node, max_context=262144):
        return {"suites": {"quality": quality_node}, "limits": {"max_context": max_context}}

    def test_defaults(self):
        out = quality_suite._parse_suite_config(self._cfg({"enabled": True}))
        self.assertEqual(out, {"repeats": 1, "tasks": None})

    def test_missing_or_non_object_node(self):
        for bad in ({}, {"suites": {}}, {"suites": {"quality": "no"}},
                    {"suites": {"quality": None}}):
            with self.assertRaises(ValueError):
                quality_suite._parse_suite_config({**bad, "limits": {"max_context": 1}})

    def test_invalid_repeats(self):
        for bad_repeats in (0, -1, "x", 1.5, None, True):
            with self.assertRaises(ValueError):
                quality_suite._parse_suite_config(
                    self._cfg({"enabled": True, "repeats": bad_repeats}))

    def test_invalid_tasks(self):
        for bad_tasks in ([], ["bogus"], ["instruction", "instruction"]):
            with self.assertRaises(ValueError):
                quality_suite._parse_suite_config(
                    self._cfg({"enabled": True, "tasks": bad_tasks}))
        with self.assertRaises(ValueError):  # tasks must be a list
            quality_suite._parse_suite_config(
                self._cfg({"enabled": True, "tasks": "instruction"}))

    def test_max_context_always_required(self):
        for bad_limit in ({}, {"max_context": 0}, {"max_context": "x"}, {"max_context": -5}):
            cfg = {"suites": {"quality": {"enabled": True}}, "limits": bad_limit}
            with self.assertRaises(ValueError):
                quality_suite._parse_suite_config(cfg)

    def test_longctx_headroom_guard(self):
        # SMALL_LONGCTX target 800 + npredict 128 => needs 928
        with mock.patch.object(quality_longctx, "QUALITY_LONGCTX", SMALL_LONGCTX):
            tight = {"suites": {"quality": {"enabled": True, "tasks": ["longctx"]}},
                     "limits": {"max_context": 900}}
            with self.assertRaises(ValueError):
                quality_suite._parse_suite_config(tight)
            roomy = {"suites": {"quality": {"enabled": True, "tasks": ["longctx"]}},
                     "limits": {"max_context": 1000}}
            out = quality_suite._parse_suite_config(roomy)
            self.assertEqual(out["tasks"], ["longctx"])

    def test_longctx_guard_skipped_without_longctx(self):
        # only the basic positive-int max_context check applies when longctx is absent
        cfg = {"suites": {"quality": {"enabled": True, "tasks": ["instruction"]}},
               "limits": {"max_context": 10}}
        out = quality_suite._parse_suite_config(cfg)
        self.assertEqual(out["tasks"], ["instruction"])

    def test_adapter_quality_capability_declaration(self):
        """All three engines declare text_exact; the base default refuses (fail fast)."""
        for cls in (LlamacppAdapter, VllmAdapter, StrataAdapter):
            self.assertIn("text_exact", cls.quality_prompt_modes)
        # fail-fast path: an adapter without text_exact is rejected before any request
        stub = object.__new__(VllmAdapter)
        stub.name = "stub"
        stub.quality_prompt_modes = ()
        with self.assertRaises(ValueError) as ctx:
            stub.validate_quality_config({})
        self.assertIn("does not support the quality suite", str(ctx.exception))
        # declared adapters pass silently
        ok = object.__new__(VllmAdapter)
        ok.name = "stub"
        ok.quality_prompt_modes = ("text_exact",)
        ok.validate_quality_config({})


# =========================================================================== check evaluation
def _facts(**overrides) -> SingleFacts:
    defaults = dict(
        text="", prompt_tokens_sent=100, prompt_n=100, cache_n=0,
        no_cache_verified=True, usage_prompt_tokens=100, predicted_n=50,
        usage_completion_tokens=50,
    )
    defaults.update(overrides)
    return SingleFacts(**defaults)


_PASSING_GRADED = [{"id": "answer", "passed": True}]


class QualityEvaluateTests(unittest.TestCase):
    def test_all_pass(self):
        checks = quality_suite._evaluate_checks(
            _facts(), None, {"npredict": 256}, _PASSING_GRADED)
        self.assertEqual(checks, {
            "exact_input_pass": True,
            "output_length_pass": True,
            "retrieval_pass": True,
            "passed": True,
        })

    def test_early_eos_within_budget_allowed(self):
        checks = quality_suite._evaluate_checks(
            _facts(predicted_n=5, usage_completion_tokens=5), None,
            {"npredict": 256}, _PASSING_GRADED)
        self.assertTrue(checks["output_length_pass"])
        self.assertTrue(checks["passed"])

    def test_predicted_n_out_of_range_fails(self):
        for bad_predicted in (0, 257, None):
            checks = quality_suite._evaluate_checks(
                _facts(predicted_n=bad_predicted, usage_completion_tokens=bad_predicted),
                None, {"npredict": 256}, _PASSING_GRADED)
            self.assertFalse(checks["output_length_pass"], bad_predicted)
            self.assertFalse(checks["passed"])

    def test_usage_completion_mismatch_fails(self):
        checks = quality_suite._evaluate_checks(
            _facts(predicted_n=50, usage_completion_tokens=49), None,
            {"npredict": 256}, _PASSING_GRADED)
        self.assertFalse(checks["output_length_pass"])

    def test_retrieval_failure(self):
        graded = [{"id": "a", "passed": True}, {"id": "b", "passed": False}]
        checks = quality_suite._evaluate_checks(
            _facts(), None, {"npredict": 256}, graded)
        self.assertFalse(checks["retrieval_pass"])
        self.assertFalse(checks["passed"])

    def test_empty_graded_fails(self):
        checks = quality_suite._evaluate_checks(
            _facts(), None, {"npredict": 256}, [])
        self.assertFalse(checks["retrieval_pass"])
        self.assertFalse(checks["passed"])

    def test_no_cache_not_verified_fails(self):
        for bad in (False, None):
            checks = quality_suite._evaluate_checks(
                _facts(no_cache_verified=bad), None, {"npredict": 256}, _PASSING_GRADED)
            self.assertFalse(checks["exact_input_pass"], bad)

    def test_usage_prompt_mismatch_fails(self):
        checks = quality_suite._evaluate_checks(
            _facts(usage_prompt_tokens=99), None, {"npredict": 256}, _PASSING_GRADED)
        self.assertFalse(checks["exact_input_pass"])

    def test_sent_vs_prompt_n_mismatch_fails(self):
        checks = quality_suite._evaluate_checks(
            _facts(prompt_tokens_sent=99), None, {"npredict": 256}, _PASSING_GRADED)
        self.assertFalse(checks["exact_input_pass"])

    def test_longctx_target_must_match(self):
        graded = _PASSING_GRADED
        miss = quality_suite._evaluate_checks(
            _facts(prompt_tokens_sent=700, prompt_n=700, usage_prompt_tokens=700),
            800, {"npredict": 128}, graded)
        self.assertFalse(miss["exact_input_pass"])
        hit = quality_suite._evaluate_checks(
            _facts(prompt_tokens_sent=800, prompt_n=800, usage_prompt_tokens=800),
            800, {"npredict": 128}, graded)
        self.assertTrue(hit["exact_input_pass"])
        self.assertTrue(hit["passed"])


# =========================================================================== end-to-end (mechanism)
class QualityEndToEndTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tmpdir = Path(self.tmp.name)
        self.key_file = self.tmpdir / "api-key"
        self.key_file.write_text("test-key\n", encoding="utf-8")

    def config_for(self, engine: str, base_url: str, *, tasks=("instruction",),
                   repeats: int = 1, warmup: bool = True) -> dict:
        cfg = copy.deepcopy(load_repo_config(engine))
        cfg["endpoint"]["base_url"] = base_url
        cfg["endpoint"]["api_key_file"] = str(self.key_file)
        cfg["warmup"] = warmup
        cfg["suites"]["quality"] = {
            "enabled": True, "repeats": repeats, "tasks": list(tasks)}
        return cfg

    def run_and_validate(self, cfg: dict, engine: str, tag: str = "quality"):
        run_id = f"{engine}/20261225-0000-{tag}"
        summary, rows = quality_suite.run_quality(cfg, run_id, tag)
        out_dir = self.tmpdir / f"out-{time.monotonic_ns()}"
        write_result(out_dir, summary, rows)
        summary_text = (out_dir / "summary.json").read_text(encoding="utf-8")
        rows_text = (out_dir / "requests.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("test-key", summary_text)
        self.assertNotIn("test-key", rows_text)
        written = json.loads(summary_text)
        self.assertEqual(
            schema_check.validate(written, schema_check.load_schema("summary.schema.json")), [])
        lines = [json.loads(line) for line in rows_text.splitlines()]
        self.assertEqual(len(lines), len(rows))
        req_schema = schema_check.load_schema("request.schema.json")
        for index, row in enumerate(lines):
            self.assertEqual(
                schema_check.validate(row, req_schema, path=f"$[{index}]"), [])
        return summary, rows

    def _stream_posts(self, state, path):
        return [r for r in state["requests"]
                if r["method"] == "POST" and r["path"] == path
                and r["body"].get("stream") is True]

    def _assert_quality_row_shape(self, row, task, seeded):
        self.assertEqual(row["suite"], "quality")
        self.assertNotIn("category", row)  # only conformance writes run.category
        self.assertIsNotNone(row["quality"])
        self.assertEqual(row["quality"]["task"], task)
        self.assertTrue(row["quality"]["family"])
        self.assertTrue(row["quality"]["checks"])  # non-empty evidence
        for chk in row["quality"]["checks"]:
            self.assertIn("id", chk)
            self.assertIn("passed", chk)
            self.assertNotIn("test", chk)
        self.assertEqual(row["quality"]["seed"] is None, not seeded)

    def test_vllm_instruction_mechanism(self):
        state = make_single_state()
        # The fake server emits fixed spec-decode counters regardless of npredict,
        # while the real engine scales them with generation length. Quality grading
        # does not use spec stats, so disable them here to avoid tripping the
        # adapter's spec invariant at quality npredict (256).
        state["vllm"]["spec"] = False
        with SingleFakeServerContext(state) as srv:
            cfg = self.config_for("engine-vllm-rocm", srv.base_url)
            summary, rows = self.run_and_validate(cfg, "engine-vllm-rocm")

        self.assertEqual(len(rows), 20)
        self.assertEqual(summary["run"]["suite"], "quality")
        self.assertNotIn("category", summary["run"])
        # protocol omits npredict (it is per-case, in cases[].params.npredict)
        self.assertNotIn("npredict", summary["protocol"])
        self.assertEqual(summary["protocol"]["prompt_mode"], "text_exact")
        self.assertEqual(summary["protocol"]["temperature"], 0)
        self.assertEqual(summary["protocol"]["seed"], 42)
        self.assertEqual(summary["protocol"]["repeats"], 1)
        self.assertTrue(summary["protocol"]["no_cache"]["verified"])
        for case in summary["cases"]:
            self.assertEqual(case["params"]["task"], "instruction")
            self.assertEqual(case["params"]["npredict"], 256)
            self.assertEqual(case["params"]["data_version"], QUALITY_DATA_VERSION)

        for row in rows:
            # T1 is fixed-prompt by default, except the word-count family, which
            # is multi-seeded so repeats measure a rate instead of a coin flip.
            self._assert_quality_row_shape(
                row, "instruction", seeded=row["case"].startswith("instr-wc-"))

        completions = self._stream_posts(state, "/v1/completions")
        self.assertEqual(len(completions), 20)
        for row, req in zip(rows, completions):
            body = req["body"]
            self.assertFalse(body["ignore_eos"])       # quality allows early EOS
            self.assertEqual(body["max_tokens"], 256)  # instruction npredict
            self.assertEqual(body["temperature"], 0)
            if row["case"].startswith("instr-wc-"):
                self.assertEqual(body["seed"], row["quality"]["seed"])
            else:
                self.assertEqual(body["seed"], 42)

    def test_avalon_instruction_mechanism(self):
        state = make_single_state()
        with SingleFakeServerContext(state) as srv:
            cfg = self.config_for("engine-llamaccp-avalon", srv.base_url)
            summary, rows = self.run_and_validate(cfg, "engine-llamaccp-avalon")

        self.assertEqual(len(rows), 20)
        self.assertEqual(summary["run"]["engine"]["adapter"], "llamacpp")
        for row in rows:
            self._assert_quality_row_shape(
                row, "instruction", seeded=row["case"].startswith("instr-wc-"))

        completions = self._stream_posts(state, "/completion")
        self.assertEqual(len(completions), 20)
        for row, req in zip(rows, completions):
            body = req["body"]
            self.assertFalse(body["ignore_eos"])
            self.assertEqual(body["n_predict"], 256)
            self.assertFalse(body["cache_prompt"])
            self.assertEqual(body["temperature"], 0)
            if row["case"].startswith("instr-wc-"):
                self.assertEqual(body["seed"], row["quality"]["seed"])
            else:
                self.assertEqual(body["seed"], 42)

    def test_strata_instruction_mechanism(self):
        state = make_single_state()
        with fake_strata_encoder(), SingleFakeServerContext(state) as srv:
            cfg = self.config_for("engine-strata-rdna3", srv.base_url)
            summary, rows = self.run_and_validate(cfg, "engine-strata-rdna3")

        self.assertEqual(len(rows), 20)
        for row in rows:
            self._assert_quality_row_shape(
                row, "instruction", seeded=row["case"].startswith("instr-wc-"))

        chat_posts = [r for r in state["requests"]
                      if r["method"] == "POST" and r["path"] == "/v1/chat/completions"]

        def content_of(req):
            msgs = req["body"].get("messages") or []
            return msgs[0].get("content", "") if msgs and isinstance(msgs[0], dict) else ""

        scored = [r for r in chat_posts
                  if not content_of(r).startswith("Explain in one short sentence")]
        self.assertEqual(len(scored), 20)
        for req in scored:
            # strata accepts ignore_eos for interface parity but must not put it
            # on the wire (OpenAI chat completion stops at EOS naturally)
            self.assertNotIn("ignore_eos", req["body"])

    def test_vllm_longctx_mechanism(self):
        state = make_single_state()
        # Same fake-server spec-counter limitation as test_vllm_instruction_mechanism.
        state["vllm"]["spec"] = False
        with mock.patch.object(quality_longctx, "QUALITY_LONGCTX", SMALL_LONGCTX):
            with SingleFakeServerContext(state) as srv:
                cfg = self.config_for("engine-vllm-rocm", srv.base_url, tasks=("longctx",))
                summary, rows = self.run_and_validate(
                    cfg, "engine-vllm-rocm", tag="qlong")

        self.assertEqual(len(rows), 4)  # 4 question types x 1 patched tier
        families = set()
        for row in rows:
            self._assert_quality_row_shape(row, "longctx", seeded=True)
            families.add(row["quality"]["family"])
        self.assertEqual(families, {"detail", "multihop", "contradiction", "attribute"})
        for case in summary["cases"]:
            self.assertEqual(case["params"]["task"], "longctx")
            self.assertEqual(case["params"]["npredict"], 128)
            self.assertEqual(case["params"]["tier"], "8k")

        completions = self._stream_posts(state, "/v1/completions")
        self.assertEqual(len(completions), 4)
        for req in completions:
            self.assertFalse(req["body"]["ignore_eos"])
            self.assertEqual(req["body"]["max_tokens"], 128)  # longctx npredict


if __name__ == "__main__":
    unittest.main()