"""Tiny stdlib HTTP client with streaming support and client-side wall timing."""
from __future__ import annotations

import http.client
import json
import time
from urllib.parse import urlsplit


class Response:
    def __init__(self, status: int, headers: dict, body: bytes, elapsed_s: float):
        self.status = status
        self.headers = headers
        self.body = body
        self.elapsed_s = elapsed_s

    def text(self) -> str:
        return self.body.decode("utf-8", "replace")

    def json(self):
        try:
            return json.loads(self.body.decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"invalid JSON response: {exc}") from exc


class HttpClient:
    """HTTP/1.1 client for one base URL. The API key stays in memory only (Bearer header)."""

    def __init__(self, base_url: str, api_key: str | None = None):
        parts = urlsplit(base_url)
        if parts.scheme != "http" or not parts.hostname or not parts.port:
            raise ValueError("endpoint base URL must look like http://<host>:<port>")
        self.host = parts.hostname
        self.port = int(parts.port)
        self.api_key = api_key or ""
        self.base_path = parts.path.rstrip("/")

    def _headers(self, auth: bool, has_body: bool) -> dict:
        headers = {
            "Accept": "*/*",
            "Connection": "close",
            "User-Agent": "llm-eval-harness/1",
        }
        if has_body:
            headers["Content-Type"] = "application/json"
        if auth and self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        return headers

    def request(self, method: str, path: str, body: dict | None = None,
                auth: bool = True, timeout: float = 10.0) -> Response:
        data = None
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = self._headers(auth, body is not None)
        started = time.monotonic()
        conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        try:
            conn.request(method, self.base_path + path, body=data, headers=headers)
            resp = conn.getresponse()
            payload = resp.read()
            return Response(resp.status, dict(resp.getheaders()), payload, time.monotonic() - started)
        finally:
            conn.close()

    def open_stream(self, method: str, path: str, body: dict | None = None,
                    auth: bool = True, timeout: float = 30.0):
        """Open a request and return (connection, response, started). Caller closes connection."""
        data = None
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = self._headers(auth, body is not None)
        started = time.monotonic()
        conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        try:
            conn.request(method, self.base_path + path, body=data, headers=headers)
            resp = conn.getresponse()
        except Exception:
            conn.close()
            raise
        return conn, resp, started
