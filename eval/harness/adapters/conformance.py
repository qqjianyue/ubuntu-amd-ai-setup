"""Interface-contract (conformance) checks shared by OpenAI-compatible adapters.

These checks are engine-specific acceptance gates (SPEC §1 / §6.6): they assert that
a real agent client can send a request and receive a contract-compliant response.
They only produce pass/fail plus structural evidence -- never throughput/latency stats.

Engine applicability is declared by each adapter's ``conformance_checks`` and by
``engine-*/config/eval.json`` ``suites.conformance`` (checks + not_applicable reasons).
"""
from __future__ import annotations

import base64
import io
import json
import wave

from .base import CheckOutcome, GEN_TIMEOUT, SIMPLE_TIMEOUT, snippet

CONFORMANCE_CHECKS = (
    "tool_schema_large",
    "tool_call_parse",
    "reasoning_effort_compat",
    "reasoning_content_split",
    "reasoning_stream_order",
    "multimodal_image",
    "multimodal_video",
    "multimodal_unsupported",
    "large_payload_multiturn",
)

DEFAULT_PARAMS = {
    "tool_count": 31,
    "tool_desc_chars": 220,
    "system_prompt_lines": 1200,
    "reasoning_effort_accepted": ["none", "minimal", "low", "medium", "high", "max"],
    "reasoning_effort_rejected": [],
    "reasoning_max_tokens": 256,
    "large_payload_rounds": 12,
    "large_payload_chars_per_round": 30000,
    "large_payload_max_tokens": [64000, 8192],
    "large_payload_include_tools": False,
}

# Minimal valid 1x1 PNG (white pixel), used as a deterministic image_url payload.
PNG_DATA_URL = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII="
)
FILLER_CHUNK = "lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor "
REASONING_PROMPT = (
    "Solve step by step: a train travels 120 km in 1.5 hours. "
    "Show your reasoning briefly, then give the final answer."
)
TOOL_NAMES = (
    "read", "write", "edit", "bash", "grep", "glob", "todowrite", "skill",
    "ask_user", "request_feature_enable", "web_fetch", "web_search", "task",
    "task_append", "task_query", "task_output", "task_stop", "show_widget",
    "update_goal", "get_goal", "tool_search", "mcp_invoke", "miniapp",
    "extension", "search_plugins", "request_plugin", "wrap_up",
    "memories_add_ad_hoc_note", "list_dir", "stat", "find",
)


def _outcome(name: str, passed: bool, error: str | None = None,
             contract: dict | None = None) -> CheckOutcome:
    return CheckOutcome(name, passed, error[:300] if error else None,
                        {"contract": contract or {}})


def _tiny_wav_data_url() -> str:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(8000)
        wav.writeframes(b"\x00\x00" * 800)
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _pdf_data_url() -> str:
    pdf = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF\n"
    return "data:application/pdf;base64," + base64.b64encode(pdf).decode("ascii")


def _build_tools(count: int, desc_chars: int) -> list[dict]:
    tools = []
    for i in range(count):
        name = TOOL_NAMES[i] if i < len(TOOL_NAMES) else f"tool_{i}"
        desc = f"Tool used by the agent to accomplish the task ({name}). " + ("x" * desc_chars)
        tools.append({
            "type": "function",
            "function": {
                "name": name,
                "description": desc,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path"],
                },
            },
        })
    return tools


def _valid_tool_call(item) -> bool:
    if not isinstance(item, dict):
        return False
    fn = item.get("function")
    if not isinstance(fn, dict):
        fn = item
    name = fn.get("name")
    if not isinstance(name, str) or not name:
        return False
    args = fn.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return False
    return isinstance(args, dict)


def _multimodal_tokens(data: dict) -> dict:
    """Collect optional image/video token counts from usage without storing response text."""
    usage = data.get("usage")
    if not isinstance(usage, dict):
        return {}
    found: dict = {}
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict):
        for key in ("image", "image_tokens", "video", "video_tokens", "audio", "audio_tokens"):
            value = details.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                found[key] = value
    multi = usage.get("multimodal_tokens")
    if isinstance(multi, dict):
        for key, value in multi.items():
            if isinstance(value, int) and not isinstance(value, bool):
                found[key] = value
    return found


class ConformanceMixin:
    """Mixin providing canonical conformance checks for OpenAI-compatible chat endpoints."""

    def run_conformance_check(self, name: str, params: dict) -> CheckOutcome:
        fn = getattr(self, "conformance_" + name, None)
        if fn is None or not callable(fn):
            return _outcome(name, False, f"unsupported conformance check: {name!r}")
        try:
            outcome = fn(params)
        except Exception as exc:  # noqa: BLE001 - record transport errors as failed checks
            return _outcome(name, False, f"{type(exc).__name__}: {exc}")
        outcome.name = name
        return outcome

    def _chat_body(self, messages: list[dict], max_tokens: int, **extra) -> dict:
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0,
            "seed": 42,
            "stream": False,
        }
        body.update(extra)
        return body

    def _conformance_post(self, body: dict, timeout: float = GEN_TIMEOUT):
        """Return (resp, data, error); on error ``error`` is a short diagnostic string."""
        bad = self._require_key("conformance")
        if bad:
            return None, None, bad.error
        try:
            resp = self.client.request(
                "POST", "/v1/chat/completions", body=body, auth=True, timeout=timeout
            )
        except Exception as exc:  # noqa: BLE001
            return None, None, f"{type(exc).__name__}: {exc}"
        if resp.status != 200:
            return resp, None, f"HTTP {resp.status}: {snippet(resp.text()) or '(empty body)'}"
        try:
            data = resp.json()
        except ValueError as exc:
            return resp, None, str(exc)
        if not isinstance(data, dict):
            return resp, None, "response is not a JSON object"
        if data.get("error"):
            return resp, data, "server error: " + snippet(json.dumps(data["error"], ensure_ascii=False))
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return resp, data, "no choices in response"
        msg = choices[0].get("message")
        if not isinstance(msg, dict):
            return resp, data, "choices[0].message is not an object"
        return resp, data, None

    # ------------------------------------------------------------------ 工具 schema
    def conformance_tool_schema_large(self, params: dict) -> CheckOutcome:
        name = "tool_schema_large"
        tools = _build_tools(params["tool_count"], params["tool_desc_chars"])
        line = "guideline line about using dedicated tools and reading context before editing files. "
        sys_prompt = (
            "You are MiniMax Code, an agentic CLI. Follow repository conventions "
            "and report results faithfully. " + (line * params["system_prompt_lines"])
        )
        body = self._chat_body(
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": "List the files in the current workspace and summarize. Use the tools."},
            ],
            max_tokens=64,
            tools=tools,
            tool_choice="auto",
        )
        evidence = {
            "tool_count": len(tools),
            "body_bytes": len(json.dumps(body, ensure_ascii=False).encode("utf-8")),
        }
        resp, data, err = self._conformance_post(body)
        evidence["status"] = resp.status if resp is not None else None
        if err:
            return _outcome(name, False, err, evidence)
        choice = data["choices"][0]
        msg = choice["message"]
        tool_calls = msg.get("tool_calls")
        evidence["finish_reason"] = choice.get("finish_reason")
        evidence["tool_calls"] = len(tool_calls) if isinstance(tool_calls, list) else 0
        if tool_calls is not None:
            if not isinstance(tool_calls, list) or not all(_valid_tool_call(tc) for tc in tool_calls):
                evidence["tool_calls_valid"] = False
                return _outcome(name, False, "invalid tool_calls structure", evidence)
        evidence["tool_calls_valid"] = True
        return _outcome(name, True, None, evidence)

    def conformance_tool_call_parse(self, params: dict) -> CheckOutcome:
        name = "tool_call_parse"
        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }]
        body = self._chat_body(
            [{"role": "user", "content": 'Call the get_weather tool with city="Beijing". Output only the tool call.'}],
            max_tokens=128,
            tools=tools,
            tool_choice="auto",
        )
        resp, data, err = self._conformance_post(body)
        evidence = {"status": resp.status if resp is not None else None, "expected_tool": "get_weather"}
        if err:
            return _outcome(name, False, err, evidence)
        tool_calls = data["choices"][0]["message"].get("tool_calls")
        if not isinstance(tool_calls, list) or not tool_calls:
            return _outcome(name, False, "no tool_calls emitted", evidence)
        fn = tool_calls[0].get("function")
        if not isinstance(fn, dict):
            fn = tool_calls[0]
        tool_name = fn.get("name")
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = None
        evidence["tool_calls"] = len(tool_calls)
        evidence["tool_name"] = tool_name
        evidence["arguments_valid"] = isinstance(args, dict)
        if tool_name != "get_weather":
            return _outcome(name, False, f"expected tool get_weather, got {tool_name!r}", evidence)
        if not isinstance(args, dict) or not args.get("city"):
            return _outcome(name, False, "tool call arguments missing city", evidence)
        return _outcome(name, True, None, evidence)

    # ------------------------------------------------------------------ 推理分离
    def conformance_reasoning_effort_compat(self, params: dict) -> CheckOutcome:
        name = "reasoning_effort_compat"
        body_base = self._chat_body(
            [{"role": "user", "content": "Reply with OK."}], max_tokens=16
        )
        accepted: dict = {}
        rejected: dict = {}
        for value in params["reasoning_effort_accepted"]:
            body = dict(body_base, reasoning_effort=value)
            resp, data, err = self._conformance_post(body, timeout=SIMPLE_TIMEOUT)
            status = resp.status if resp is not None else None
            accepted[value] = status
            if err:
                return _outcome(name, False, f"reasoning_effort={value!r}: {err}",
                                {"accepted": accepted, "rejected": rejected})
        for value in params["reasoning_effort_rejected"]:
            bad = self._require_key(name)
            if bad:
                return _outcome(name, False, bad.error, {"accepted": accepted, "rejected": rejected})
            body = dict(body_base, reasoning_effort=value)
            try:
                resp = self.client.request("POST", "/v1/chat/completions", body=body,
                                           auth=True, timeout=SIMPLE_TIMEOUT)
            except Exception as exc:  # noqa: BLE001
                return _outcome(name, False, f"{type(exc).__name__}: {exc}",
                                {"accepted": accepted, "rejected": rejected})
            rejected[value] = resp.status
            if resp.status != 400:
                return _outcome(name, False,
                                f"reasoning_effort={value!r} expected HTTP 400, got {resp.status}",
                                {"accepted": accepted, "rejected": rejected})
        return _outcome(name, True, None, {"accepted": accepted, "rejected": rejected})

    def conformance_reasoning_content_split(self, params: dict) -> CheckOutcome:
        name = "reasoning_content_split"
        body = self._chat_body(
            [{"role": "user", "content": REASONING_PROMPT}],
            max_tokens=params["reasoning_max_tokens"],
        )
        resp, data, err = self._conformance_post(body)
        evidence = {"status": resp.status if resp is not None else None}
        if err:
            return _outcome(name, False, err, evidence)
        msg = data["choices"][0]["message"]
        reasoning = msg.get("reasoning_content")
        content = msg.get("content")
        evidence["reasoning_chars"] = len(reasoning) if isinstance(reasoning, str) else 0
        evidence["content_chars"] = len(content) if isinstance(content, str) else 0
        if not isinstance(reasoning, str) or not reasoning.strip():
            return _outcome(name, False, "missing reasoning_content in response", evidence)
        if not isinstance(content, str) or not content.strip():
            return _outcome(name, False, "missing content in response", evidence)
        leaked = "<think>" in content or "</think>" in content
        evidence["think_tags_leaked"] = leaked
        if leaked:
            return _outcome(name, False, "think tags leaked into content", evidence)
        if reasoning.strip() == content.strip():
            return _outcome(name, False, "reasoning_content and content are identical", evidence)
        return _outcome(name, True, None, evidence)

    def conformance_reasoning_stream_order(self, params: dict) -> CheckOutcome:
        name = "reasoning_stream_order"
        bad = self._require_key(name)
        if bad:
            return _outcome(name, False, bad.error)
        body = self._chat_body(
            [{"role": "user", "content": REASONING_PROMPT}],
            max_tokens=params["reasoning_max_tokens"],
            stream=True,
            stream_options={"include_usage": True},
        )
        try:
            conn, resp, _ = self.client.open_stream(
                "POST", "/v1/chat/completions", body=body, auth=True, timeout=GEN_TIMEOUT
            )
        except Exception as exc:  # noqa: BLE001
            return _outcome(name, False, f"{type(exc).__name__}: {exc}")
        evidence = {"status": resp.status, "reasoning_chunks": 0,
                    "content_chunks": 0, "late_reasoning_chunks": 0}
        try:
            if resp.status != 200:
                return _outcome(name, False,
                                f"HTTP {resp.status}: {snippet(resp.read().decode('utf-8', 'replace'))}",
                                evidence)
            saw_content = False
            terminated = False
            while True:
                raw = resp.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    terminated = True
                    break
                if not payload:
                    continue
                try:
                    event = json.loads(payload)
                except ValueError as exc:
                    return _outcome(name, False, f"invalid SSE JSON: {exc}", evidence)
                if not isinstance(event, dict):
                    continue
                if event.get("error"):
                    return _outcome(name, False, "server error: " + snippet(json.dumps(event["error"])),
                                    evidence)
                for choice in event.get("choices") or []:
                    if not isinstance(choice, dict):
                        continue
                    delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
                    has_reasoning = isinstance(delta.get("reasoning_content"), str) and bool(delta["reasoning_content"])
                    has_content = isinstance(delta.get("content"), str) and bool(delta["content"])
                    if has_reasoning:
                        evidence["reasoning_chunks"] += 1
                        if saw_content:
                            evidence["late_reasoning_chunks"] += 1
                    if has_content:
                        evidence["content_chunks"] += 1
                        saw_content = True
                    if choice.get("finish_reason"):
                        terminated = True
        except Exception as exc:  # noqa: BLE001
            return _outcome(name, False, f"{type(exc).__name__}: {exc}", evidence)
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass
        if evidence["reasoning_chunks"] == 0 or evidence["content_chunks"] == 0:
            return _outcome(name, False, "stream missing reasoning_content or content delta", evidence)
        if evidence["late_reasoning_chunks"]:
            return _outcome(name, False, "reasoning delta emitted after content delta", evidence)
        if not terminated:
            return _outcome(name, False, "stream ended without [DONE] or finish_reason", evidence)
        return _outcome(name, True, None, evidence)

    # ------------------------------------------------------------------ 多模态
    def conformance_multimodal_image(self, params: dict) -> CheckOutcome:
        name = "multimodal_image"
        body = self._chat_body(
            [{"role": "user", "content": [
                {"type": "text", "text": "What color is this image? Reply with one word."},
                {"type": "image_url", "image_url": {"url": PNG_DATA_URL}},
            ]}],
            max_tokens=32,
        )
        resp, data, err = self._conformance_post(body)
        evidence = {"status": resp.status if resp is not None else None, "part_type": "image_url"}
        if err:
            return _outcome(name, False, err, evidence)
        evidence.update(_multimodal_tokens(data))
        return _outcome(name, True, None, evidence)

    def conformance_multimodal_video(self, params: dict) -> CheckOutcome:
        name = "multimodal_video"
        url = params.get("video_data_url")
        if not url:
            return _outcome(name, False, "params.video_data_url is required for multimodal_video")
        body = self._chat_body(
            [{"role": "user", "content": [
                {"type": "text", "text": "Describe the frame order of this short video."},
                {"type": "video_url", "video_url": {"url": url}},
            ]}],
            max_tokens=64,
        )
        resp, data, err = self._conformance_post(body)
        evidence = {"status": resp.status if resp is not None else None, "part_type": "video_url"}
        if err:
            return _outcome(name, False, err, evidence)
        evidence.update(_multimodal_tokens(data))
        return _outcome(name, True, None, evidence)

    def conformance_multimodal_unsupported(self, params: dict) -> CheckOutcome:
        name = "multimodal_unsupported"
        expected = 400
        cases = {
            "audio": {"type": "audio_url", "audio_url": {"url": _tiny_wav_data_url()}},
            "file": {"type": "file", "file": {"filename": "doc.pdf", "file_data": _pdf_data_url()}},
        }
        observed: dict = {}
        bad = self._require_key(name)
        if bad:
            return _outcome(name, False, bad.error, {"expected_status": expected})
        for label, part in cases.items():
            body = self._chat_body(
                [{"role": "user", "content": [{"type": "text", "text": "Read this attachment."}, part]}],
                max_tokens=16,
            )
            try:
                resp = self.client.request("POST", "/v1/chat/completions", body=body,
                                           auth=True, timeout=SIMPLE_TIMEOUT)
            except Exception as exc:  # noqa: BLE001
                return _outcome(name, False, f"{label}: {type(exc).__name__}: {exc}",
                                {"expected_status": expected, "observed": observed})
            observed[label] = resp.status
            if resp.status != expected:
                return _outcome(name, False,
                                f"{label}: expected HTTP {expected}, got {resp.status}: {snippet(resp.text())}",
                                {"expected_status": expected, "observed": observed})
        return _outcome(name, True, None, {"expected_status": expected, "observed": observed})

    # ------------------------------------------------------------------ 超大载荷
    def conformance_large_payload_multiturn(self, params: dict) -> CheckOutcome:
        name = "large_payload_multiturn"
        rounds = params["large_payload_rounds"]
        chars_per_round = params["large_payload_chars_per_round"]
        filler = (FILLER_CHUNK * ((chars_per_round // len(FILLER_CHUNK)) + 1))[:chars_per_round]
        messages: list[dict] = [{"role": "system", "content": "You are an agent."}]
        for i in range(rounds):
            messages.append({"role": "user", "content": filler})
            messages.append({"role": "assistant", "content": f"ok {i}"})
        messages.append({"role": "user", "content": "Reply with OK."})
        extra = {}
        if params["large_payload_include_tools"]:
            extra["tools"] = _build_tools(6, 200)
            extra["tool_choice"] = "auto"
        evidence = {
            "rounds": rounds,
            "chars_per_round": chars_per_round,
            "body_bytes": 0,
            "status": {},
        }
        for max_tokens in params["large_payload_max_tokens"]:
            body = self._chat_body(messages, max_tokens=max_tokens, **extra)
            evidence["body_bytes"] = len(json.dumps(body, ensure_ascii=False).encode("utf-8"))
            resp, data, err = self._conformance_post(body)
            evidence["status"][str(max_tokens)] = resp.status if resp is not None else None
            if err:
                return _outcome(name, False, f"max_tokens={max_tokens}: {err}", evidence)
            choice = data["choices"][0]
            evidence["finish_reason_" + str(max_tokens)] = choice.get("finish_reason")
            if isinstance(data.get("usage"), dict):
                prompt_tokens = data["usage"].get("prompt_tokens")
                if isinstance(prompt_tokens, int):
                    evidence["prompt_tokens_" + str(max_tokens)] = prompt_tokens
        return _outcome(name, True, None, evidence)
