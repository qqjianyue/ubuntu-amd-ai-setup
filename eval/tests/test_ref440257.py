"""Offline tests for the ref440257 shared suite (SPEC §6.3).

Run from the repo root:
    python -m unittest discover -s eval/tests -t . -p "test_*.py" -v
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.harness import prompts, schema_check  # noqa: E402
from eval.harness.adapters.llamacpp import LlamacppAdapter  # noqa: E402
from eval.harness.cli import main as cli_main  # noqa: E402
from eval.harness.engine_config import load_engine_config  # noqa: E402
from eval.harness.result import write_result  # noqa: E402
from eval.harness.suites import ref440257  # noqa: E402
from eval.tests.test_single import (  # noqa: E402
    SingleFakeServerContext,
    fake_strata_encoder,
    make_single_state,
)

SMALL_NIAH = (("4K", 600),)
AVALON_NIAH = (("4K", 800),)  # fake chat template adds ~9 tokens


def load_repo_config(engine: str) -> dict:
    return load_engine_config(REPO_ROOT / engine / "config" / "eval.json")


class Ref440257Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tmpdir = Path(self.tmp.name)
        self.key_file = self.tmpdir / "api-key"
        self.key_file.write_text("test-key\n", encoding="utf-8")

    def config_for(self, engine: str, base_url: str, *, npredict: int = 8,
                   repeats: int = 1, warmup: bool = True) -> dict:
        cfg = copy.deepcopy(load_repo_config(engine))
        cfg["endpoint"]["base_url"] = base_url
        cfg["endpoint"]["api_key_file"] = str(self.key_file)
        cfg["warmup"] = warmup
        cfg["suites"]["ref440257"] = {
            "enabled": True,
            "npredict": npredict,
            "repeats": repeats,
        }
        return cfg

    def run_and_validate(self, cfg: dict, engine: str, tag: str = "ref440257"):
        run_id = f"{engine}/20261225-0000-{tag}"
        summary, rows = ref440257.run_ref440257(cfg, run_id, tag)
        out_dir = self.tmpdir / f"out-{time.monotonic_ns()}"
        write_result(out_dir, summary, rows)
        summary_text = (out_dir / "summary.json").read_text(encoding="utf-8")
        rows_text = (out_dir / "requests.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("test-key", summary_text)
        self.assertNotIn("test-key", rows_text)
        written = json.loads(summary_text)
        self.assertEqual(
            schema_check.validate(written, schema_check.load_schema("summary.schema.json")), []
        )
        lines = [json.loads(line) for line in rows_text.splitlines()]
        self.assertEqual(len(lines), len(rows))
        req_schema = schema_check.load_schema("request.schema.json")
        for index, row in enumerate(lines):
            self.assertEqual(
                schema_check.validate(row, req_schema, path=f"$[{index}]"), []
            )
        return summary, rows, out_dir

    # ------------------------------------------------------------------ prompts
    def test_ref440257_prompt_constants_and_builders(self):
        self.assertEqual([task for task, _ in prompts.REF_SHORT],
                         ["english_tech", "code_hip", "chinese_reasoning"])
        self.assertEqual(list(prompts.REF_NIAH),
                         [("4K", 3090), ("16K", 12298), ("32K", 24574)])
        self.assertIn("ModelScope 440257", prompts.REF440257_REFERENCE)

        for label, target in prompts.REF_NIAH:
            code = prompts.niah_code(label)
            self.assertEqual(code, f"RDNA3-W7900D-{label}")
            text = prompts.build_niah_text(len, target, code, f"tag-{label}-r0")
            self.assertEqual(len(text), target)
            self.assertEqual(text.count(code), 1)
            self.assertIn(f"verification code for this document is {code}", text)
            self.assertIn("Verification code: ", text)

        text_a = prompts.build_niah_text(len, 600, "RDNA3-W7900D-4K", "tag-a")
        text_b = prompts.build_niah_text(len, 600, "RDNA3-W7900D-4K", "tag-b")
        self.assertEqual(len(text_a), 600)
        self.assertEqual(len(text_b), 600)
        self.assertNotEqual(text_a, text_b)
        with self.assertRaises(RuntimeError):
            prompts.build_niah_text(len, 10, "RDNA3-W7900D-4K", "tag")
        with self.assertRaises(ValueError):
            prompts.ref_short_prompt("missing_task")

    # ------------------------------------------------------------------ vLLM path
    def test_ref440257_vllm_text_exact_runs_and_records(self):
        state = make_single_state()
        with mock.patch.object(prompts, "REF_NIAH", SMALL_NIAH), \
                SingleFakeServerContext(state) as srv:
            cfg = self.config_for("engine-vllm-rocm", srv.base_url, npredict=8, repeats=2)
            summary, rows, _ = self.run_and_validate(cfg, "engine-vllm-rocm")

        self.assertTrue(summary["checks"]["passed"], summary["checks"]["failed"])
        self.assertEqual(summary["checks"]["failed"], [])
        self.assertEqual(summary["reference"], prompts.REF440257_REFERENCE)
        self.assertEqual(summary["protocol"]["prompt_mode"], "text_exact")
        self.assertEqual(summary["protocol"]["no_cache"]["method"],
                         "cache_salt+tokenize_chat_text")
        self.assertTrue(summary["protocol"]["no_cache"]["verified"])
        self.assertEqual(summary["protocol"]["metric_source"]["prefill_tok_s"], "metrics")
        self.assertEqual(summary["protocol"]["npredict"], 8)
        self.assertEqual(summary["protocol"]["repeats"], 2)

        engine = summary["run"]["engine"]
        self.assertEqual(engine["id"], "engine-vllm-rocm")
        self.assertEqual(engine["runtime"]["engine_version"], "0.35.0+rocm101")
        self.assertTrue(engine["runtime"]["spec_decode"]["available"])

        case_names = [case["case"] for case in summary["cases"]]
        self.assertEqual(case_names,
                         ["english_tech", "code_hip", "chinese_reasoning", "niah-4K"])
        for case in summary["cases"]:
            self.assertEqual(case["checks"], {"passed": 2, "total": 2})
            self.assertEqual(case["stats"]["prefill_tok_s"]["n"], 2)
            self.assertEqual(case["stats"]["draft_accept_rate"]["median"], 0.375)  # 3/8
            self.assertEqual(case["stats"]["mean_accept_len"]["median"], 1.75)     # 1+3/4
            self.assertEqual(case["stats"]["decode_tok_s"]["median"], 16.0)        # 8/0.5s
        niah_case = summary["cases"][-1]
        self.assertEqual(niah_case["params"]["input_tokens"], 600)
        self.assertEqual(niah_case["params"]["expected_code"], "RDNA3-W7900D-4K")
        self.assertEqual(niah_case["params"]["retrieval"], "code")
        self.assertEqual(niah_case["stats"]["prefill_tok_s"]["median"], 2400.0)  # 600/0.25s
        short_case = summary["cases"][0]
        self.assertEqual(short_case["params"]["task"], "english_tech")
        self.assertEqual(short_case["params"]["input_tokens"],
                         len(prompts.ref_short_prompt("english_tech")))
        self.assertEqual(short_case["params"]["retrieval"], "nonempty")

        self.assertEqual(len(rows), 8)
        self.assertEqual([row["name"] for row in rows[:2]],
                         ["english_tech-r0", "english_tech-r1"])
        for row in rows:
            self.assertEqual(row["suite"], "ref440257")
            self.assertTrue(row["no_cache_verified"])
            self.assertTrue(row["checks"]["passed"], row["error"])
            self.assertIsNone(row["error"])
            self.assertEqual(row["predicted_n"], 8)
            self.assertEqual(row["prompt_n"], row["input_tokens_target"])
            self.assertEqual(row["prompt_tokens_sent"], row["input_tokens_target"])
            self.assertEqual(row["true_decode_steps"], 5)  # 8 - 3 accepted
        niah_rows = [row for row in rows if row["case"] == "niah-4K"]
        for row in niah_rows:
            self.assertEqual(row["input_tokens_target"], 600)
            self.assertEqual(row["prompt_tokens_sent"], 600)
            self.assertEqual(row["prompt_n"], 600)
            self.assertTrue(row["checks"]["retrieval_pass"])

        tokenize_posts = [r for r in state["requests"]
                          if r["method"] == "POST" and r["path"] == "/tokenize"]
        short_tok = [r for r in tokenize_posts
                     if r["body"]["messages"][0]["content"]
                     == prompts.ref_short_prompt("english_tech")]
        self.assertTrue(short_tok)
        self.assertEqual(short_tok[0]["body"]["chat_template_kwargs"],
                         {"enable_thinking": False})
        self.assertTrue(short_tok[0]["body"]["add_generation_prompt"])
        self.assertEqual(short_tok[0]["body"]["model"], "qwen4-35b-a3b")
        niah_tok = [r for r in tokenize_posts
                    if len(r["body"]["messages"][0]["content"]) == 600
                    and "RDNA3-W7900D-4K" in r["body"]["messages"][0]["content"]]
        self.assertTrue(niah_tok)

        completions = [r for r in state["requests"]
                       if r["method"] == "POST" and r["path"] == "/v1/completions"
                       and r["body"].get("stream") is True]
        self.assertEqual(len(completions), 8)
        self.assertEqual(len({r["body"]["cache_salt"] for r in completions}), 8)
        for req, row in zip(completions, rows):
            body = req["body"]
            self.assertIsInstance(body["prompt"], list)
            self.assertEqual(len(body["prompt"]), row["input_tokens_target"])
            self.assertEqual(body["max_tokens"], 8)
            self.assertTrue(body["ignore_eos"])
            self.assertEqual(body["temperature"], 0)
            self.assertEqual(body["seed"], 42)

    def test_ref440257_vllm_retrieval_failure_marks_only_niah_failed(self):
        state = make_single_state()
        state["vllm"]["omit_niah_code"] = True
        with mock.patch.object(prompts, "REF_NIAH", SMALL_NIAH), \
                SingleFakeServerContext(state) as srv:
            cfg = self.config_for("engine-vllm-rocm", srv.base_url, npredict=8, repeats=1)
            summary, rows, _ = self.run_and_validate(
                cfg, "engine-vllm-rocm", tag="fail"
            )
        self.assertFalse(summary["checks"]["passed"])
        self.assertEqual(summary["checks"]["failed"], ["niah-4K/r0"])
        by_case = {row["case"]: row for row in rows}
        for task in ("english_tech", "code_hip", "chinese_reasoning"):
            self.assertTrue(by_case[task]["checks"]["passed"], by_case[task]["error"])
        niah_row = by_case["niah-4K"]
        self.assertTrue(niah_row["checks"]["exact_input_pass"])
        self.assertTrue(niah_row["checks"]["output_length_pass"])
        self.assertFalse(niah_row["checks"]["retrieval_pass"])
        self.assertFalse(niah_row["checks"]["passed"])
        self.assertIn("RDNA3-W7900D-4K", niah_row["error"])
        self.assertEqual(summary["cases"][-1]["checks"], {"passed": 0, "total": 1})
        self.assertEqual(summary["cases"][-1]["stats"], {})

    # ------------------------------------------------------------------ Strata path
    def test_ref440257_strata_runs_via_offline_tokenizer_encoder(self):
        state = make_single_state()
        with mock.patch.object(prompts, "REF_NIAH", SMALL_NIAH), \
                fake_strata_encoder(), SingleFakeServerContext(state) as srv:
            cfg = self.config_for("engine-strata-rdna3", srv.base_url,
                                  npredict=8, repeats=1)
            summary, rows, _ = self.run_and_validate(cfg, "engine-strata-rdna3")
        self.assertTrue(summary["checks"]["passed"], summary["checks"]["failed"])
        self.assertEqual(summary["protocol"]["no_cache"]["method"],
                         "cache_prompt_false+server_cache_on+unique_niah_text")
        self.assertTrue(summary["protocol"]["no_cache"]["verified"])
        self.assertEqual(summary["protocol"]["metric_source"]["draft_accept_rate"], "timings")
        engine = summary["run"]["engine"]
        self.assertEqual(engine["profile"], "dflash2")
        self.assertEqual(engine["speculative"], "dflash2")
        self.assertEqual(len(rows), 4)
        for row in rows:
            self.assertTrue(row["checks"]["passed"], row["error"])
            self.assertEqual(row["draft_n"], 12)
            self.assertEqual(row["draft_n_accepted"], 6)
            self.assertEqual(row["predicted_n"], 8)
            self.assertEqual(row["prefill_ms"], 120)
            self.assertEqual(row["decode_ms"], 600)
        niah_row = [row for row in rows if row["case"] == "niah-4K"][0]
        self.assertEqual(niah_row["input_tokens_target"], 600)
        self.assertEqual(niah_row["prompt_tokens_sent"], 600)
        self.assertEqual(niah_row["prompt_n"], 600)
        self.assertTrue(niah_row["checks"]["retrieval_pass"])
        chat_posts = [r for r in state["requests"]
                      if r["method"] == "POST" and r["path"] == "/v1/chat/completions"]
        niah_posts = [r for r in chat_posts
                      if "RDNA3-W7900D-4K" in r["body"]["messages"][0]["content"]]
        self.assertEqual(len(niah_posts), 1)
        niah_text = niah_posts[0]["body"]["messages"][0]["content"]
        self.assertEqual(len(niah_text), 600)
        self.assertFalse(niah_posts[0]["body"]["cache_prompt"])
        self.assertEqual(niah_posts[0]["body"]["chat_template_kwargs"],
                         {"enable_thinking": False})
        stats = summary["cases"][-1]["stats"]
        self.assertEqual(stats["prefill_tok_s"]["median"], 5000.0)  # 600/0.12s
        self.assertEqual(stats["decode_tok_s"]["median"], 13.33)   # 8/0.6s
        self.assertEqual(stats["mean_accept_len"]["median"], 4.0)  # 8/(8-6)

    # ------------------------------------------------------------------ Avalon path
    def test_ref440257_avalon_text_exact_runs_via_apply_template_tokenize(self):
        state = make_single_state()
        with mock.patch.object(prompts, "REF_NIAH", AVALON_NIAH), \
                SingleFakeServerContext(state) as srv:
            cfg = self.config_for("engine-llamaccp-avalon", srv.base_url,
                                  npredict=8, repeats=2)
            summary, rows, _ = self.run_and_validate(cfg, "engine-llamaccp-avalon")
        self.assertTrue(summary["checks"]["passed"], summary["checks"]["failed"])
        self.assertEqual(summary["checks"]["failed"], [])
        self.assertEqual(summary["reference"], prompts.REF440257_REFERENCE)
        self.assertEqual(summary["protocol"]["prompt_mode"], "text_exact")
        self.assertEqual(summary["protocol"]["no_cache"]["method"],
                         "cache_prompt_false+apply_template_tokenize")
        self.assertTrue(summary["protocol"]["no_cache"]["verified"])
        self.assertEqual(summary["protocol"]["metric_source"]["prefill_tok_s"], "timings")
        self.assertEqual(summary["protocol"]["npredict"], 8)
        self.assertEqual(summary["protocol"]["repeats"], 2)
        self.assertEqual(summary["run"]["engine"]["id"], "engine-llamaccp-avalon")
        self.assertEqual(summary["run"]["engine"]["adapter"], "llamacpp")

        case_names = [case["case"] for case in summary["cases"]]
        self.assertEqual(case_names,
                         ["english_tech", "code_hip", "chinese_reasoning", "niah-4K"])
        for case in summary["cases"]:
            self.assertEqual(case["checks"], {"passed": 2, "total": 2})
            self.assertEqual(case["stats"]["prefill_tok_s"]["n"], 2)
            self.assertEqual(case["stats"]["draft_accept_rate"]["median"], 0.5)  # 4/8
            self.assertEqual(case["stats"]["mean_accept_len"]["median"], 2.0)   # 8/(8-4)
            self.assertEqual(case["stats"]["decode_tok_s"]["median"], 16.0)     # 8/0.5s
        niah_case = summary["cases"][-1]
        self.assertEqual(niah_case["params"]["input_tokens"], 800)
        self.assertEqual(niah_case["params"]["expected_code"], "RDNA3-W7900D-4K")
        self.assertEqual(niah_case["stats"]["prefill_tok_s"]["median"], 8000.0)  # 800/0.1s

        self.assertEqual(len(rows), 8)
        for row in rows:
            self.assertEqual(row["suite"], "ref440257")
            self.assertTrue(row["checks"]["passed"], row["error"])
            self.assertIsNone(row["error"])
            self.assertEqual(row["predicted_n"], 8)
            self.assertEqual(row["prompt_n"], row["input_tokens_target"])
            self.assertEqual(row["prompt_tokens_sent"], row["input_tokens_target"])
            self.assertEqual(row["cache_n"], 0)
            self.assertTrue(row["no_cache_verified"])

        templates = [r for r in state["requests"]
                     if r["method"] == "POST" and r["path"] == "/apply-template"]
        # 12 exact count calls for 2 NIAH trials + 1 per short-text trial
        self.assertGreaterEqual(len(templates), 8)
        for req in templates:
            self.assertEqual(req["body"]["chat_template_kwargs"], {"enable_thinking": False})
            self.assertTrue(req["body"]["add_generation_prompt"])
            self.assertNotIn("content", req["body"])
        tokenizes = [r for r in state["requests"]
                     if r["method"] == "POST" and r["path"] == "/tokenize"]
        self.assertEqual(len(tokenizes), len(templates))
        for req in tokenizes:
            self.assertIsInstance(req["body"].get("content"), str)
            self.assertNotIn("messages", req["body"])
        completions = [r for r in state["requests"]
                       if r["method"] == "POST" and r["path"] == "/completion"
                       and r["body"].get("stream") is True]
        self.assertEqual(len(completions), 8)
        for req, row in zip(completions, rows):
            body = req["body"]
            self.assertIsInstance(body["prompt"], list)
            self.assertEqual(len(body["prompt"]), row["input_tokens_target"])
            self.assertEqual(body["n_predict"], 8)
            self.assertFalse(body["cache_prompt"])
            self.assertEqual(body["temperature"], 0)
            self.assertEqual(body["seed"], 42)
            self.assertTrue(body["ignore_eos"])

    def test_ref440257_avalon_retrieval_failure_marks_only_niah_failed(self):
        state = make_single_state()
        state["avalon"]["omit_niah_code"] = True
        with mock.patch.object(prompts, "REF_NIAH", AVALON_NIAH), \
                SingleFakeServerContext(state) as srv:
            cfg = self.config_for("engine-llamaccp-avalon", srv.base_url,
                                  npredict=8, repeats=1)
            summary, rows, _ = self.run_and_validate(
                cfg, "engine-llamaccp-avalon", tag="fail"
            )
        self.assertFalse(summary["checks"]["passed"])
        self.assertEqual(summary["checks"]["failed"], ["niah-4K/r0"])
        by_case = {row["case"]: row for row in rows}
        for task in ("english_tech", "code_hip", "chinese_reasoning"):
            self.assertTrue(by_case[task]["checks"]["passed"], by_case[task]["error"])
        niah_row = by_case["niah-4K"]
        self.assertTrue(niah_row["checks"]["exact_input_pass"])
        self.assertTrue(niah_row["checks"]["output_length_pass"])
        self.assertFalse(niah_row["checks"]["retrieval_pass"])
        self.assertIn("RDNA3-W7900D-4K", niah_row["error"])
        self.assertEqual(summary["cases"][-1]["stats"], {})

    def test_ref440257_avalon_preflight_failures_are_explicit(self):
        state = make_single_state()
        state["props"].pop("chat_template", None)
        with SingleFakeServerContext(state) as srv:
            cfg = self.config_for("engine-llamaccp-avalon", srv.base_url,
                                  npredict=8, repeats=1, warmup=False)
            with self.assertRaises(RuntimeError) as ctx:
                ref440257.run_ref440257(cfg, "engine-llamaccp-avalon/20261225-0000-ref", "ref")
            self.assertIn("missing chat_template", str(ctx.exception))

            state["props"]["chat_template"] = "{{ messages }}"
            state["avalon"]["apply_template_fail"] = True
            with self.assertRaises(RuntimeError) as ctx:
                ref440257.run_ref440257(cfg, "engine-llamaccp-avalon/20261225-0000-ref", "ref")
            self.assertIn("POST /apply-template HTTP 500", str(ctx.exception))

            state["avalon"]["apply_template_fail"] = False
            state["avalon"]["tokenize_fail"] = True
            with self.assertRaises(RuntimeError) as ctx:
                ref440257.run_ref440257(cfg, "engine-llamaccp-avalon/20261225-0000-ref", "ref")
            self.assertIn("POST /tokenize HTTP 500", str(ctx.exception))

    # ------------------------------------------------------------------ CLI / validation
    def test_cli_run_local_dispatches_ref440257(self):
        state = make_single_state()
        with mock.patch.object(prompts, "REF_NIAH", SMALL_NIAH), \
                SingleFakeServerContext(state) as srv:
            cfg = self.config_for("engine-vllm-rocm", srv.base_url,
                                  npredict=8, repeats=1, warmup=False)
            cfg_path = self.tmpdir / "eval.json"
            cfg_path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
            out_dir = self.tmpdir / "ref-result"
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = cli_main([
                    "run-local", "--config", str(cfg_path), "--suite", "ref440257",
                    "--run-id", "engine-vllm-rocm/20261225-0000-ref",
                    "--tag", "ref", "--out-dir", str(out_dir),
                ])
        self.assertEqual(code, 0, stderr.getvalue())
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["run"]["suite"], "ref440257")
        self.assertTrue(summary["checks"]["passed"])
        self.assertIn("[PASS] niah-4K-r0", stdout.getvalue())

    def test_cli_run_local_dispatches_avalon_ref440257(self):
        state = make_single_state()
        with mock.patch.object(prompts, "REF_NIAH", AVALON_NIAH), \
                SingleFakeServerContext(state) as srv:
            cfg = self.config_for("engine-llamaccp-avalon", srv.base_url,
                                  npredict=8, repeats=1, warmup=False)
            cfg_path = self.tmpdir / "eval-avalon.json"
            cfg_path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
            out_dir = self.tmpdir / "avalon-ref-result"
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = cli_main([
                    "run-local", "--config", str(cfg_path), "--suite", "ref440257",
                    "--run-id", "engine-llamaccp-avalon/20261225-0000-ref",
                    "--tag", "ref", "--out-dir", str(out_dir),
                ])
        self.assertEqual(code, 0, stderr.getvalue())
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["run"]["suite"], "ref440257")
        self.assertEqual(summary["run"]["engine"]["adapter"], "llamacpp")
        self.assertTrue(summary["checks"]["passed"])
        self.assertIn("[PASS] niah-4K-r0", stdout.getvalue())

    def test_ref440257_capability_and_config_validation(self):
        avalon_cfg = copy.deepcopy(
            load_repo_config("engine-llamaccp-avalon")
        )
        avalon_cfg["endpoint"]["base_url"] = "http://127.0.0.1:9"
        avalon_cfg["endpoint"]["api_key_file"] = str(self.key_file)
        avalon_cfg["suites"]["ref440257"] = {"enabled": True, "npredict": 8, "repeats": 1}
        with mock.patch.object(LlamacppAdapter, "ref440257_prompt_modes", ()):
            with self.assertRaises(ValueError) as ctx:
                ref440257.run_ref440257(
                    avalon_cfg, "engine-llamaccp-avalon/20261225-0000-ref", "ref"
                )
        self.assertIn("does not support the ref440257 suite", str(ctx.exception))

        bad_cfg = copy.deepcopy(load_repo_config("engine-vllm-rocm"))
        bad_cfg["endpoint"]["api_key_file"] = str(self.key_file)
        bad_cfg["suites"]["ref440257"] = {"enabled": True, "npredict": 0, "repeats": 1}
        with self.assertRaises(ValueError) as ctx:
            ref440257.run_ref440257(bad_cfg, "engine-vllm-rocm/20261225-0000-ref", "ref")
        self.assertIn("npredict must be a positive integer", str(ctx.exception))

        bad_cfg["suites"]["ref440257"] = {"enabled": True, "npredict": 256, "repeats": 1}
        bad_cfg["limits"]["max_context"] = 24574  # max NIAH target + npredict > limit
        with self.assertRaises(ValueError) as ctx:
            ref440257.run_ref440257(bad_cfg, "engine-vllm-rocm/20261225-0000-ref", "ref")
        self.assertIn("exceeds limits.max_context", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
