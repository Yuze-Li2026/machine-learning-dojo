#!/usr/bin/env python3
"""Live end-to-end HTTP smoke test against Vite proxy + local Python runner."""
from __future__ import annotations

import json
import sys
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:5173"


def main() -> int:
    for path in ("/api/health", "/"):
        url = f"{BASE}{path}"
        with urllib.request.urlopen(url, timeout=8) as resp:
            body = resp.read().decode("utf-8")
            print(f"[GET {resp.status}] {url} ({len(body)} bytes)")

    with urllib.request.urlopen(f"{BASE}/api/curriculum", timeout=8) as resp:
        cur = json.loads(resp.read().decode("utf-8"))
    print(
        f"[CURRICULUM] units={len(cur['units'])} sources={len(cur['provenance']['sources'])} "
        f"datasets={len(cur['datasets'])} audit_ok={cur['audit']['ok']}"
    )
    assert cur["audit"]["ok"], "Provenance audit must be ok"

    for u in cur["units"]:
        payload = json.dumps(
            {"unit_id": u["id"], "code": u["reference_code"], "params": {}}
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{BASE}/api/evaluate",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            res = json.loads(resp.read().decode("utf-8"))
        assert res["passed"], f"Unit {u['id']} failed: {res}"
        assert res["trace"] is not None, f"Unit {u['id']} missing trace"
        print(
            f"  [API PASS] {u['order']:02d} {u['id']:<22} "
            f"tests={res['passed_count']}/{res['total_count']} "
            f"trace={res['trace']['kind']} ({res['duration_ms']:.1f} ms)"
        )

    print(f"\nALL {len(cur['units'])} LIVE HTTP PROXY EVALUATIONS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
