"""
HTTP wrapper over the same tool dispatch table.

Not every agent host speaks MCP stdio. This exposes the identical tools over
HTTP so Grok, OpenCode, Antigravity, or a plain curl all drive one warm process
— which matters because model load is the dominant cost (seconds), while a tool
call is milliseconds.

Standard library only, deliberately: a hiring tool that touches candidate PII
should not be hostage to a web framework's dependency graph or transitive
CVEs it doesn't control.

Run:
  modern-recruiter serve                         # 127.0.0.1:8077

Endpoints:
  GET  /health                     liveness + index counts
  GET  /tools                      tool specs (JSON schema)
  GET  /tools/openai               same, as OpenAI function-calling definitions
  POST /call                       body = {"name": ..., "arguments": {...}}
  POST /call/{tool_name}           body = tool arguments

Binds to loopback by default: the corpus holds candidate PII (names, emails,
phone numbers), so it must not be exposed on a network interface without
authentication in front of it.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


def _ensure_path() -> None:
    ai_root = Path(__file__).resolve().parent.parent
    if str(ai_root) not in sys.path:
        sys.path.insert(0, str(ai_root))


_ensure_path()

from agent_resume.api import TOOL_SPECS, dispatch  # noqa: E402

_TOOL_NAMES = {t["name"] for t in TOOL_SPECS}
_dispatch_lock = threading.Lock()

MAX_BODY_BYTES = 4 * 1024 * 1024


def _openai_tools() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t.get("parameters") or {"type": "object", "properties": {}},
            },
        }
        for t in TOOL_SPECS
    ]


def _health() -> dict[str, Any]:
    from agent_resume.api import resume_status

    st = resume_status()
    return {
        "ok": True,
        "chunks": st.get("chunks"),
        "people": st.get("people"),
        "embed_backend": st.get("embed_backend"),
        "reranker": st.get("reranker"),
        "rag_home": st.get("rag_home"),
        "mandates": len(st.get("mandates") or []),
        "memory": st.get("memory"),
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "ModernRecruiter/0.1"

    def log_message(self, fmt: str, *args: Any) -> None:  # quieter default logging
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    # -- helpers -----------------------------------------------------------

    def _send(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> tuple[dict | None, str]:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return None, "bad Content-Length"
        if length <= 0:
            return {}, ""
        if length > MAX_BODY_BYTES:
            return None, "body too large"
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            return None, f"invalid JSON: {exc}"
        if not isinstance(data, dict):
            return None, "body must be a JSON object"
        return data, ""

    def _run(self, name: str, args: dict) -> None:
        if name not in _TOOL_NAMES:
            self._send(404, {"ok": False, "error": f"unknown_tool:{name}"})
            return
        # The runtime holds a single embedder/index; serialize calls so concurrent
        # clients cannot interleave inside non-threadsafe model code.
        with _dispatch_lock:
            result = dispatch(name, args)
        self._send(200 if result.get("ok", True) else 400, result)

    # -- routes ------------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path.rstrip("/") or "/"
        try:
            if path == "/health":
                self._send(200, _health())
            elif path == "/tools":
                self._send(200, {"ok": True, "tools": TOOL_SPECS})
            elif path == "/tools/openai":
                self._send(200, {"ok": True, "tools": _openai_tools()})
            elif path == "/":
                self._send(
                    200,
                    {
                        "ok": True,
                        "service": "modern-recruiter",
                        "endpoints": ["/health", "/tools", "/tools/openai", "/call"],
                        "tool_count": len(TOOL_SPECS),
                    },
                )
            else:
                self._send(404, {"ok": False, "error": "not_found", "path": path})
        except Exception as exc:
            self._send(500, {"ok": False, "error": f"{type(exc).__name__}:{exc}"})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path.rstrip("/") or "/"
        body, err = self._read_json()
        if err:
            self._send(400, {"ok": False, "error": err})
            return
        body = body or {}
        try:
            if path == "/call":
                name = body.get("name") or ""
                args = body.get("arguments") or {}
                if not name:
                    self._send(400, {"ok": False, "error": "missing 'name'"})
                    return
                if not isinstance(args, dict):
                    self._send(400, {"ok": False, "error": "'arguments' must be an object"})
                    return
                self._run(name, args)
            elif path.startswith("/call/"):
                self._run(path[len("/call/") :], body)
            else:
                self._send(404, {"ok": False, "error": "not_found", "path": path})
        except Exception as exc:
            self._send(500, {"ok": False, "error": f"{type(exc).__name__}:{exc}"})


def main() -> None:
    host = os.environ.get("RESUME_HTTP_HOST", "127.0.0.1")
    port = int(os.environ.get("RESUME_HTTP_PORT", "8077"))
    if host not in {"127.0.0.1", "localhost", "::1"}:
        print(
            f"WARNING: binding to {host} exposes candidate PII (emails, phones) "
            "beyond this machine. Put authentication in front of it.",
            file=sys.stderr,
        )

    # Warm the index before accepting traffic so the first request is not slow.
    try:
        from agent_resume.runtime import get_runtime

        rt = get_runtime()
        print(
            f"index ready: {rt['collection'].count()} chunks · {rt['embed_backend']}",
            file=sys.stderr,
        )
    except Exception as exc:
        print(f"warm-up failed (serving anyway): {exc}", file=sys.stderr)

    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"serving on http://{host}:{port}  ({len(TOOL_SPECS)} tools)", file=sys.stderr)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
