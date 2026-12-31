#!/usr/bin/env python3
"""
Zero-dependency local native Python execution server for Machine Learning Dojo.

Listens on 127.0.0.1:8765 (proxied by Vite `/api/*` during local development).
Executes learner code inside an isolated child process with a strict timeout
guard so infinite loops never hang or crash the studio server.
"""
from __future__ import annotations

import json
import os
import platform
import secrets
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.sync_web_bundle import build_curriculum_payload  # noqa: E402

HOST = "127.0.0.1"
PORT = int(os.environ.get("DOJO_PORT", "8765"))
EVAL_TIMEOUT_SEC = float(os.environ.get("DOJO_EVAL_TIMEOUT", "25"))
SESSION_TOKEN = os.environ.get("DOJO_SESSION_TOKEN", "")
ALLOWED_ORIGINS = {"http://localhost:5173", "http://127.0.0.1:5173"}
MAX_REQUEST_BYTES = 256 * 1024
EVAL_SLOTS = threading.BoundedSemaphore(2)
REQUEST_TIMEOUT_SEC = 15


def evaluate_in_subprocess(unit_id: str, code: str, params: dict) -> dict:
    payload = json.dumps({"unit_id": unit_id, "code": code, "params": params}, ensure_ascii=False)
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "dojo.eval_worker"],
            input=payload,
            capture_output=True,
            text=True,
            encoding="utf-8",
            cwd=str(PROJECT_ROOT),
            timeout=EVAL_TIMEOUT_SEC,
            # Do not pass the server authentication token to evaluated learner code.
            env={**{k: v for k, v in os.environ.items() if k != "DOJO_SESSION_TOKEN"},
                 "PYTHONIOENCODING": "utf-8"},
        )
    except subprocess.TimeoutExpired:
        return {
            "unit_id": unit_id,
            "passed": False,
            "passed_count": 0,
            "total_count": 1,
            "duration_ms": round(EVAL_TIMEOUT_SEC * 1000.0, 1),
            "stdout": "",
            "error": (
                f"TimeoutError: Execution exceeded {EVAL_TIMEOUT_SEC:.0f}s limit and was terminated safely.\n"
                "Hint: Check for infinite loops, non-converging while loops, or unvectorized O(n^3) loops."
            ),
            "tests": [
                {
                    "id": "timeout_guard",
                    "name": "本地子进程执行超时保护",
                    "passed": False,
                    "message": f"执行超过 {EVAL_TIMEOUT_SEC:.0f} 秒上限已被安全中止，请排查死循环或未向量化瓶颈。",
                }
            ],
            "metrics": {},
            "trace": None,
        }

    if proc.returncode != 0 or not proc.stdout.strip():
        return {
            "unit_id": unit_id,
            "passed": False,
            "passed_count": 0,
            "total_count": 1,
            "duration_ms": 0.0,
            "stdout": proc.stdout,
            "error": proc.stderr or f"Worker exited with code {proc.returncode}",
            "tests": [
                {
                    "id": "worker_crash",
                    "name": "本地子进程运行状态",
                    "passed": False,
                    "message": "评估子进程异常终止，详见下方错误堆栈。",
                }
            ],
            "metrics": {},
            "trace": None,
        }

    return json.loads(proc.stdout)


class DojoRequestHandler(BaseHTTPRequestHandler):
    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(REQUEST_TIMEOUT_SEC)

    def _trusted_gateway(self, *, require_origin: bool) -> bool:
        # Browser fetch metadata is defense in depth, not a replacement for
        # the per-session token. Native callers may omit Fetch Metadata headers.
        host = self.headers.get("Host", "")
        expected_hosts = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        supplied = self.headers.get("X-Dojo-Session", "")
        origin = self.headers.get("Origin")
        fetch_site = self.headers.get("Sec-Fetch-Site")
        return (
            host in expected_hosts
            and bool(SESSION_TOKEN)
            and secrets.compare_digest(SESSION_TOKEN.encode(), supplied.encode())
            and (origin in ALLOWED_ORIGINS if require_origin else origin is None or origin in ALLOWED_ORIGINS)
            and fetch_site in (None, "same-origin")
        )

    def _send_json(self, status: int, payload: dict) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        sys.stdout.write(f"[runner] {self.address_string()} - {format % args}\n")
        sys.stdout.flush()

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._send_json(405, {"error": "Cross-origin requests are not supported."})

    def do_GET(self) -> None:  # noqa: N802
        if not self._trusted_gateway(require_origin=False):
            self._send_json(403, {"error": "Unauthorized native gateway request."})
            return
        if self.path == "/api/health":
            self._send_json(
                200,
                {
                    "status": "ok",
                    "engine": "local-python-trusted",
                    "python": platform.python_version(),
                    "numpy": np.__version__,
                    "timeout_sec": EVAL_TIMEOUT_SEC,
                },
            )
            return

        if self.path == "/api/curriculum":
            try:
                self._send_json(200, build_curriculum_payload())
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return

        self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/api/evaluate":
            self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})
            return

        # A subprocess timeout is NOT an OS security sandbox. Only the trusted
        # local Vite proxy may submit learner code; never expose this service.
        if not self._trusted_gateway(require_origin=True):
            self._send_json(403, {"error": "Unauthorized native evaluation request."})
            return
        if self.headers.get_content_type() != "application/json":
            self._send_json(415, {"error": "Expected application/json."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_REQUEST_BYTES:
                self._send_json(413, {"error": "Invalid or oversized request."})
                return
            raw = self.rfile.read(length)
            if len(raw) != length:
                self._send_json(400, {"error": "Incomplete JSON request."})
                return
            body = json.loads(raw.decode("utf-8"))
            unit_id, code = body["unit_id"], body["code"]
            params = body.get("params", {})
            if not isinstance(unit_id, str) or not isinstance(code, str) or not isinstance(params, dict):
                raise ValueError("unit_id and code must be strings; params must be an object")
        except Exception as exc:
            self._send_json(400, {"error": f"Invalid JSON request: {exc}"})
            return

        if not EVAL_SLOTS.acquire(blocking=False):
            self._send_json(503, {"error": "Native engine is busy; wait for the current runs to finish."})
            return
        try:
            result = evaluate_in_subprocess(unit_id, code, params)
            self._send_json(200, result)
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})
        finally:
            EVAL_SLOTS.release()


def main() -> None:
    if not SESSION_TOKEN:
        raise SystemExit("Start the native engine using npm run dev (session token required).")
    server = ThreadingHTTPServer((HOST, PORT), DojoRequestHandler)
    print(f"[runner] Machine Learning Dojo trusted-local engine listening on http://{HOST}:{PORT}")
    print(f"[runner] Python {platform.python_version()} | NumPy {np.__version__} | Timeout {EVAL_TIMEOUT_SEC:.0f}s")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[runner] Shutting down.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
