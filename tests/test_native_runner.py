"""HTTP entry-point regression tests for the trusted-local native runner."""
from __future__ import annotations

import http.client
import json
import os
import threading
import unittest
from unittest.mock import patch
from http.server import ThreadingHTTPServer
from pathlib import Path

from dojo import harness
from server import runner_server


class TestNativeRunnerHTTP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_token = runner_server.SESSION_TOKEN
        runner_server.SESSION_TOKEN = "test-session-token"
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), runner_server.DojoRequestHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()
        runner_server.SESSION_TOKEN = cls.old_token

    def request(self, method="POST", *, headers=None, body=None, path="/api/evaluate"):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=40)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            response = conn.getresponse()
            return response.status, dict(response.getheaders()), json.loads(response.read())
        finally:
            conn.close()

    def authorized_headers(self):
        return {"Content-Type": "application/json", "X-Dojo-Session": "test-session-token",
                "Origin": "http://localhost:5173"}

    def test_missing_token_is_rejected(self):
        headers = self.authorized_headers()
        headers.pop("X-Dojo-Session")
        status, _, _ = self.request(headers=headers, body="{}")
        self.assertEqual(status, 403)

    def test_cross_site_and_missing_origin_are_rejected(self):
        for origin in ("https://example.invalid", "null", None):
            headers = self.authorized_headers()
            if origin is None:
                headers.pop("Origin")
            else:
                headers["Origin"] = origin
            status, response_headers, _ = self.request(headers=headers, body="{}")
            self.assertEqual(status, 403)
            self.assertNotIn("Access-Control-Allow-Origin", response_headers)
        status, response_headers, _ = self.request(method="OPTIONS")
        self.assertEqual(status, 405)
        self.assertNotIn("Access-Control-Allow-Origin", response_headers)

    def test_host_and_fetch_site_validation(self):
        for extra in ({"Host": "study.invalid:8765"}, {"Sec-Fetch-Site": "cross-site"},
                      {"Sec-Fetch-Site": "same-site"}):
            with self.subTest(extra=extra):
                headers = {**self.authorized_headers(), **extra}
                status, _, _ = self.request(headers=headers, body="{}")
                self.assertEqual(status, 403)

    def test_health_requires_gateway_token(self):
        status, _, _ = self.request(method="GET", path="/api/health")
        self.assertEqual(status, 403)
        headers = {"X-Dojo-Session": "test-session-token", "Sec-Fetch-Site": "same-origin"}
        status, _, payload = self.request(method="GET", headers=headers, path="/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(payload["engine"], "local-python-trusted")

    def test_invalid_parameter_shape_rejected(self):
        body = json.dumps({"unit_id": "linear-regression", "code": "pass", "params": []})
        status, _, _ = self.request(headers=self.authorized_headers(), body=body)
        self.assertEqual(status, 400)

    def test_concurrency_limit_rejects_without_starting_worker(self):
        self.assertTrue(runner_server.EVAL_SLOTS.acquire(blocking=False))
        self.assertTrue(runner_server.EVAL_SLOTS.acquire(blocking=False))
        try:
            with patch.object(runner_server, "evaluate_in_subprocess") as evaluate:
                body = json.dumps({"unit_id": "linear-regression", "code": "pass", "params": {}})
                status, _, _ = self.request(headers=self.authorized_headers(), body=body)
                self.assertEqual(status, 503)
                evaluate.assert_not_called()
        finally:
            runner_server.EVAL_SLOTS.release()
            runner_server.EVAL_SLOTS.release()

    def test_bad_content_type_rejected(self):
        headers = self.authorized_headers()
        headers["Content-Type"] = "text/plain"
        status, _, _ = self.request(headers=headers, body="{}")
        self.assertEqual(status, 415)

    def test_request_size_limit(self):
        headers = self.authorized_headers()
        headers["Content-Length"] = str(runner_server.MAX_REQUEST_BYTES + 1)
        status, _, _ = self.request(headers=headers, body=" ")
        self.assertEqual(status, 413)

    def test_reference_passes_via_native_http_entry_point(self):
        unit = "linear-regression"
        # Append instead of prepend, preserving any future imports and module docstring.
        code = (Path(harness.find_unit_dir(unit)) / "reference.py").read_text(encoding="utf-8")
        code += "\nimport os as _os\nassert 'DOJO_SESSION_TOKEN' not in _os.environ\nprint('中文 café')\n"
        # Reproduce Windows' non-UTF-8 locale while verifying the actual HTTP + subprocess route.
        with patch.dict(os.environ, {"PYTHONUTF8": "0", "PYTHONIOENCODING": "cp1252"}):
            status, _, result = self.request(headers=self.authorized_headers(),
                                              body=json.dumps({"unit_id": unit, "code": code, "params": {}}, ensure_ascii=False).encode("utf-8"))
        self.assertEqual(status, 200)
        self.assertTrue(result["passed"], result)
        self.assertIsNotNone(result["trace"])
        self.assertIn("中文 café", result["stdout"])


if __name__ == "__main__":
    unittest.main()
