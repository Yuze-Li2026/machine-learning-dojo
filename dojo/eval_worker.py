#!/usr/bin/env python3
"""
Isolated subprocess evaluation worker invoked by `server/runner_server.py`.

Reads JSON `{unit_id, code, params}` from stdin, executes `dojo.harness.evaluate_code`,
and prints the strictly JSON-safe evaluation payload to stdout.
Running inside a child process ensures learner infinite loops or crashes can be
killed cleanly via timeout without ever blocking the host server.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dojo import harness  # noqa: E402


def main() -> int:
    # The native JSON wire protocol is UTF-8 regardless of the OS locale.
    raw = sys.stdin.buffer.read().decode("utf-8")
    req = json.loads(raw)
    result = harness.evaluate_code(
        str(req["unit_id"]),
        str(req["code"]),
        params=req.get("params") or {},
    )
    sys.stdout.buffer.write(json.dumps(result, ensure_ascii=False).encode("utf-8"))
    sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
