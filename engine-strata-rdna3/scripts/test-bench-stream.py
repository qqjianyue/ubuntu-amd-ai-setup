#!/usr/bin/env python3
"""test-bench-stream.py — bench-stream.py 的本地单元测试（假 HTTP + 假 tokenizer，不联网、不连远端）。

覆盖：
  * exact_prompt 二分构造恰好 target token 的 prompt（假 encoder：1 字符 = 1 token），3 个暗号都在；
  * exact_niah 精确构造 NIAH 文档，校验串 RDNA3-W7900D-<CTX> 在文档中段，不同 trial 内容不同；
  * ref440257 套件：3 个短任务 + 3 档 NIAH，cell 汇总与通过判据（NIAH 缺校验串必须失败）；
  * 流式 /v1/chat/completions 响应解析（content / usage / timings），Authorization: Bearer 头；
  * 正常 2 档 × 2 轮 → rc 0，summary 中位数正确（prefill/decode/draft 接受率/VRAM/mem）；
  * cache_n != 0 → exact_input_pass 失败、rc 1、failed 非空；
  * 暗号复述缺失 → retrieval_pass 失败、rc 1；
  * /health loaded=false → rc 2 拒绝运行。
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import tempfile
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
FAILED = 0


def check(ok: bool, msg: str) -> None:
    global FAILED
    if ok:
        print(f"  PASS  {msg}")
    else:
        print(f"  FAIL  {msg}")
        FAILED += 1


STATE: dict = {
    "loaded": True, "cache_n": 0, "npredict": 16, "omit_code": None, "omit_niah": None,
    "auth": [], "requests": 0, "max_context": 131072,
}
CODES = ["ALPHA-7391", "BRAVO-2846", "CHARLIE-6158"]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # silence
        pass

    def _json(self, obj, code=200):
        raw = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/health":
            self._json({"status": "ok", "loaded": STATE["loaded"], "max_context": STATE["max_context"],
                        "model": "qwen4-35b-a3b", "service": "strata"})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self._json({"error": "not found"}, 404)
            return
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}") if n else {}
        STATE["auth"].append(self.headers.get("Authorization"))
        text = body["messages"][0]["content"]
        warm = text.startswith("Explain how a refrigerator")
        if not warm:
            STATE["requests"] += 1
        codes = [c for c in CODES if c != STATE["omit_code"]]
        content = " ".join(codes) + " done"
        found = re.search(r"RDNA3-W7900D-[0-9A-Za-z]+", text)
        if found and found.group(0) != STATE["omit_niah"]:
            content = found.group(0) + " " + content
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def send(obj):
            self.wfile.write(("data: " + json.dumps(obj) + "\n\n").encode())
            self.wfile.flush()

        send({"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": body.get("model", "m"),
              "choices": [{"index": 0, "delta": {"content": content if not warm else "ok"}, "finish_reason": None}]})
        if warm:
            final = {"choices": [], "usage": {"prompt_tokens": len(text), "completion_tokens": 8},
                     "timings": {"cache_n": 0, "prompt_n": len(text), "prompt_ms": 500.0,
                                 "prompt_per_second": len(text) / 0.5, "predicted_n": 8,
                                 "predicted_ms": 100.0, "predicted_per_second": 80.0}}
        else:
            final = {"choices": [], "usage": {"prompt_tokens": len(text), "completion_tokens": STATE["npredict"]},
                     "timings": {"cache_n": STATE["cache_n"], "prompt_n": len(text),
                                 "prompt_ms": 1000.0, "prompt_per_second": float(len(text)),
                                 "predicted_n": STATE["npredict"], "predicted_ms": 512.0,
                                 "predicted_per_second": round(STATE["npredict"] / 0.512, 2),
                                 "draft_n": 32, "draft_n_accepted": 24}}
        send(final)
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class FakeEncoder:
    """1 char == 1 token；encode_prompt 的签名与 serve.Server 一致。"""
    def __init__(self, cfg):  # noqa: ARG002
        pass

    def encode_prompt(self, messages, tools=None, kwargs=None, store=True):  # noqa: ARG002
        return list(range(len(messages[0]["content"])))


def load_bench(env: dict):
    old = dict(os.environ)
    os.environ.update({k: str(v) for k, v in env.items()})
    spec = importlib.util.spec_from_file_location("bench_stream_under_test", HERE / "bench-stream.py")
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    finally:
        os.environ.clear()
        os.environ.update(old)
    mod.make_encoder = lambda cfg: FakeEncoder(cfg)  # noqa: ARG005
    return mod


def run_case(base: str, tmp: Path, tag: str, lengths="512,1024", repeats=2, npredict=16, suite=None):
    cfg = tmp / "run.json"
    cfg.write_text(json.dumps({"tokenizer": str(tmp), "model_name": "qwen4-35b-a3b"}), encoding="utf-8")
    keyf = tmp / "api-key"
    keyf.write_text("test-key-123\n", encoding="utf-8")
    out = tmp / f"out-{tag}"
    mod = load_bench({
        "STRATA_SRC": str(tmp), "STRATA_CFG": str(cfg), "STRATA_CFG_NOTE": "",
        "BENCH_URL": base, "BENCH_API_KEY_FILE": str(keyf), "BENCH_LENGTHS": lengths,
        "BENCH_REPEATS": str(repeats), "BENCH_NPREDICT": str(npredict), "BENCH_OUT": str(out),
        "BENCH_TAG": tag, "BENCH_SAMPLE_S": "0.05", **({"BENCH_SUITE": suite} if suite else {}),
    })
    rc = mod.main()
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8")) if (out / "summary.json").is_file() else None
    rows = [json.loads(ln) for ln in (out / "results.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()] \
        if (out / "results.jsonl").is_file() else []
    return rc, summary, rows, mod


def main() -> int:
    # 本地 stub：serve.frontend.openai_to_messages（bench-stream.py 在 exact_prompt 里惰性 import）
    serve_mod = types.ModuleType("serve")
    fe_mod = types.ModuleType("serve.frontend")
    fe_mod.openai_to_messages = lambda payload: (payload["messages"], None, payload.get("chat_template_kwargs") or {})
    sys.modules.setdefault("serve", serve_mod)
    sys.modules["serve.frontend"] = fe_mod

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    print(f"fake server on {base}")

    try:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)

            print("== exact_prompt ==")
            mod = load_bench({"STRATA_SRC": str(tmp), "BENCH_OUT": str(tmp / "x")})
            svc = FakeEncoder({})
            for target in (512, 1024, 2048):
                text = mod.exact_prompt(svc, "qwen4-35b-a3b", target, f"t{target}")
                check(len(text) == target, f"target {target} -> exact {len(text)} tokens")
                check(all(c in text for c in CODES), f"target {target}: 3 codes present")
            try:
                mod.exact_prompt(svc, "qwen4-35b-a3b", 32, "tiny")
                check(False, "target smaller than minimal prompt must be rejected")
            except RuntimeError as e:
                check("minimal prompt" in str(e), f"target smaller than minimal prompt rejected: {e}")
            t1 = mod.exact_prompt(svc, "qwen4-35b-a3b", 512, "trial-a")
            t2 = mod.exact_prompt(svc, "qwen4-35b-a3b", 512, "trial-b")
            check(t1 != t2, "different trials produce different prompts")

            print("== exact_niah ==")
            for target in (600, 1200):
                text = mod.exact_niah(svc, "qwen4-35b-a3b", target, "RDNA3-W7900D-4K", f"t{target}")
                check(len(text) == target, f"NIAH target {target} -> exact {len(text)} tokens")
                check("RDNA3-W7900D-4K" in text, f"NIAH target {target}: check string present")
                idx = text.index("RDNA3-W7900D-4K")
                check(int(0.2 * len(text)) < idx < int(0.8 * len(text)),
                      f"NIAH target {target}: code embedded near the document middle (pos {idx}/{len(text)})")
            n1 = mod.exact_niah(svc, "qwen4-35b-a3b", 800, "RDNA3-W7900D-4K", "trial-a")
            n2 = mod.exact_niah(svc, "qwen4-35b-a3b", 800, "RDNA3-W7900D-4K", "trial-b")
            check(n1 != n2, "different NIAH trials produce different prompts")
            try:
                mod.exact_niah(svc, "qwen4-35b-a3b", 32, "RDNA3-W7900D-4K", "tiny")
                check(False, "NIAH target smaller than minimal prompt must be rejected")
            except RuntimeError as e:
                check("minimal prompt" in str(e), f"NIAH target smaller than minimal prompt rejected: {e}")

            print("== happy path: 2 lengths x 2 repeats ==")
            STATE.update({"loaded": True, "cache_n": 0, "npredict": 16, "omit_code": None, "omit_niah": None,
                          "auth": [], "requests": 0})
            rc, summary, rows, _ = run_case(base, tmp, "ok")
            check(rc == 0, f"bench rc == 0 (got {rc})")
            check(len(rows) == 4, f"4 measured rows (got {len(rows)})")
            check(all(r["passed"] for r in rows), "all rows passed (exact input, output len, retrieval)")
            check(all(r["cache_n"] == 0 and r["no_cache_verified"] for r in rows), "cache_n == 0 verified on every row")
            check(all(r["draft_accept_rate"] == 0.75 for r in rows), "draft_accept_rate = 24/32 = 0.75")
            check(all(r["true_decode_steps"] == max(16 - 24, 0) for r in rows),
                  "true_decode_steps = max(predicted_n - accepted, 0)")
            check(all(r["tag"] == "ok" and r["target"] in (512, 1024) for r in rows), "rows carry tag/target")
            check(all(a == "Bearer test-key-123" for a in STATE["auth"]), "Authorization: Bearer <key from file> sent")
            check(STATE["requests"] == 4, f"4 non-warmup requests hit the server (got {STATE['requests']})")
            s512 = summary["cells"]["512"]
            check(s512["prefill_tps_median"] == 512.0, f"512-token prefill median 512.0 (got {s512['prefill_tps_median']})")
            check(s512["decode_tps_median"] == round(16 / 0.512, 2), f"decode median = npredict/0.512 (got {s512['decode_tps_median']})")
            check(s512["draft_accept_rate_median"] == 0.75 and s512["passed_requests"] == 2, "draft accept median + pass count")
            check(summary["passed"] is True and summary["failed"] == [], "summary passed")
            has_proc = Path("/proc/meminfo").is_file()
            check(s512["vram_peak_gib_max"] is not None and (s512["mem_available_min_gib"] is not None or not has_proc),
                  "VRAM/RAM sampled (RAM value only readable on Linux)")
            check(json.loads((tmp / "out-ok" / "n512-r0.json").read_text(encoding="utf-8"))["content"].count("ALPHA-7391") == 1,
                  "per-request json saved with content")

            print("== ref440257 suite: 3 short tasks + 3 NIAH ==")
            STATE.update({"loaded": True, "cache_n": 0, "npredict": 16, "omit_code": None, "omit_niah": None,
                          "auth": [], "requests": 0})
            rc, summary, rows, _ = run_case(base, tmp, "ref", repeats=1, npredict=16, suite="ref440257")
            check(rc == 0, f"ref440257 rc == 0 (got {rc})")
            check(len(rows) == 6, f"ref440257 has 6 measured rows with repeats=1 (got {len(rows)})")
            check(STATE["requests"] == 6, f"6 non-warmup requests hit the server (got {STATE['requests']})")
            want_cells = {"english_tech", "code_hip", "chinese_reasoning", "niah_4K", "niah_16K", "niah_32K"}
            check(summary is not None and summary.get("suite") == "ref440257", "summary carries suite=ref440257")
            check(set(summary["cells"]) == want_cells, f"cells are the 3 short tasks + 3 NIAH (got {sorted(summary['cells'])})")
            check(summary["passed"] is True and summary["failed"] == [], "ref440257 summary passed")
            for label, target in (("4K", 3090), ("16K", 12298), ("32K", 24574)):
                r = next(x for x in rows if x["name"] == f"niah-{label}-r0")
                check(r["target"] == target and r["prompt_n"] == target and r["prompt_tokens_usage"] == target,
                      f"NIAH {label}: exact {target} input tokens (got {r['prompt_n']})")
                check(r["expected_code"] == f"RDNA3-W7900D-{label}" and r["retrieval_pass"],
                      f"NIAH {label}: check string {r['expected_code']} retrieved")
                check(r["exact_input_pass"] and r["output_length_pass"] and r["passed"], f"NIAH {label}: row passed")
                c = summary["cells"][f"niah_{label}"]
                check(c["group"] == "niah" and c["target_tokens"] == target and c["passed_requests"] == 1,
                      f"NIAH {label}: cell metadata/target/pass count")
            for task in ("english_tech", "code_hip", "chinese_reasoning"):
                r = next(x for x in rows if x["name"] == f"short-{task}-r0")
                check(r["task"] == task and r["group"] == "short" and r["exact_input_pass"] and r["passed"],
                      f"short {task}: prompt counted, exact input, passed")
                c = summary["cells"][task]
                check(c["group"] == "short" and c["task"] == task and c["passed_requests"] == 1,
                      f"short {task}: cell metadata/pass count")

            print("== ref440257 NIAH missing check string must fail ==")
            STATE.update({"loaded": True, "cache_n": 0, "npredict": 16, "omit_code": None,
                          "omit_niah": "RDNA3-W7900D-4K", "auth": [], "requests": 0})
            rc, summary, rows, _ = run_case(base, tmp, "refbad", repeats=1, npredict=16, suite="ref440257")
            check(rc == 1, f"ref440257 rc == 1 when NIAH check string missing (got {rc})")
            check(summary is not None and summary["failed"] == ["niah-4K-r0"],
                  f"only niah-4K-r0 failed (got {None if summary is None else summary['failed']})")
            r4 = next(x for x in rows if x["name"] == "niah-4K-r0")
            check(not r4["retrieval_pass"] and r4["exact_input_pass"] and not r4["passed"],
                  "missing NIAH check: retrieval false while input still exact")
            check(sum(1 for r in rows if r["passed"]) == 5, "other 5 ref440257 rows still pass")

            print("== cache_n != 0 must fail ==")
            STATE.update({"loaded": True, "cache_n": 7, "npredict": 16, "omit_code": None, "omit_niah": None,
                          "auth": [], "requests": 0})
            rc, summary, rows, _ = run_case(base, tmp, "cachebad")
            check(rc == 1, f"rc == 1 when cache_n != 0 (got {rc})")
            check(summary is not None and not summary["passed"] and len(summary["failed"]) == 4, "summary failed lists 4")
            check(all(not r["exact_input_pass"] for r in rows), "exact_input_pass false when cache_n > 0")

            print("== missing code (retrieval) must fail ==")
            STATE.update({"loaded": True, "cache_n": 0, "npredict": 16, "omit_code": "BRAVO-2846", "omit_niah": None,
                          "auth": [], "requests": 0})
            rc, summary, rows, _ = run_case(base, tmp, "codebad")
            check(rc == 1, f"rc == 1 when a code is missing (got {rc})")
            check(all(not r["retrieval_pass"] for r in rows), "retrieval_pass false")
            check(all(r["exact_input_pass"] for r in rows), "input still exact")

            print("== not loaded -> rc 2 ==")
            STATE.update({"loaded": False, "cache_n": 0, "npredict": 16, "omit_code": None, "omit_niah": None,
                          "auth": [], "requests": 0})
            rc, summary, rows, _ = run_case(base, tmp, "notloaded")
            check(rc == 2 and summary is None, f"rc == 2 and no summary (got rc={rc})")

            print("== length > max_context rejected locally ==")
            STATE.update({"loaded": True, "cache_n": 0, "npredict": 16, "omit_code": None, "omit_niah": None,
                          "auth": [], "requests": 0})
            rc, summary, rows, _ = run_case(base, tmp, "toolong", lengths="131072", repeats=1)
            check(rc == 2 and summary is None, f"rc == 2 when length+npredict > max_context (got {rc})")
    finally:
        server.shutdown()
        server.server_close()

    print()
    if FAILED == 0:
        print("ALL PASS")
        return 0
    print(f"FAILED: {FAILED} assertions")
    return 1


if __name__ == "__main__":
    sys.exit(main())
