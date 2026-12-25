#!/usr/bin/env python3
"""
Verifies the emitted static GitHub-Pages / Pyodide WASM bundle (`dist/dojo-bundle/`).

Mirrors `src/services/pyodideWorker.ts` step-for-step:
  1. Loads `dist/dojo-bundle/curriculum.json` and `dist/dojo-bundle/py_runtime.json`.
  2. Unpacks all Python modules, raw datasets, and gzip-compressed text corpora
     into an isolated temporary virtual root directory.
  3. Imports `dojo.harness` strictly from that unpacked bundle and executes all
     15 units' reference implementations to confirm 100% pass + valid traces.
"""
from __future__ import annotations

import base64
import gzip
import importlib
import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BUNDLE_DIR = PROJECT_ROOT / "dist" / "dojo-bundle"


def main() -> int:
    cur_path = BUNDLE_DIR / "curriculum.json"
    rt_path = BUNDLE_DIR / "py_runtime.json"
    assert cur_path.exists() and rt_path.exists(), f"Missing static bundle in {BUNDLE_DIR} (run npm run build first)"

    curriculum = json.loads(cur_path.read_text(encoding="utf-8"))
    runtime = json.loads(rt_path.read_text(encoding="utf-8"))
    assert curriculum["audit"]["ok"], "Bundled provenance audit is not ok"
    # Verify every unit has English visualizer labels & exact slider step alignment
    for u in curriculum["units"]:
        v = u["visualizer"]
        assert v.get("title_en"), f"Missing visualizer.title_en in {u['id']}"
        for c in v.get("controls", []):
            assert c.get("label_en"), f"Missing control label_en in {u['id']}/{c['key']}"
            if c.get("type") == "slider":
                mn, mx, st, df = float(c["min"]), float(c["max"]), float(c["step"]), float(c["default"])
                k = (df - mn) / st
                assert abs(k - round(k)) < 1e-6 and mn - 1e-9 <= df <= mx + 1e-9, (
                    f"Slider {u['id']}/{c['key']} default={df} not aligned to min={mn}, step={st}"
                )
    print(
        f"[static-bundle] curriculum.json={cur_path.stat().st_size / 1024:.1f} KB | "
        f"py_runtime.json={rt_path.stat().st_size / 1024:.1f} KB | units={len(curriculum['units'])}"
    )

    with tempfile.TemporaryDirectory(prefix="dojo_vfs_") as tmp:
        vfs = Path(tmp)
        raw_dir = vfs / "datasets" / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)

        for rel_path, content in runtime["py_files"].items():
            dest = vfs / rel_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")

        for fname, b64 in runtime["raw_files_b64"].items():
            (raw_dir / fname).write_bytes(base64.b64decode(b64))

        for fname, b64 in runtime.get("raw_files_gz_b64", {}).items():
            (raw_dir / fname).write_bytes(gzip.decompress(base64.b64decode(b64)))

        # Isolate sys.path so we import strictly from the unpacked static VFS bundle
        orig_path = list(sys.path)
        for mod_name in [m for m in list(sys.modules) if m == "dojo" or m.startswith("dojo.")]:
            sys.modules.pop(mod_name, None)
        sys.path.insert(0, str(vfs))
        try:
            harness = importlib.import_module("dojo.harness")
            units_dir = vfs / "dojo" / "units"
            for u in curriculum["units"]:
                res = harness.evaluate_code(
                    u["id"],
                    u["reference_code"],
                    units_dir=units_dir,
                    raw_dir=raw_dir,
                )
                assert res["passed"] and res["trace"] is not None, f"Static VFS failed on {u['id']}: {res}"
                print(
                    f"  [VFS PASS] {u['order']:02d} {u['id']:<22} "
                    f"tests={res['passed_count']}/{res['total_count']} trace={res['trace']['kind']}"
                )
        finally:
            sys.path[:] = orig_path

    print(f"\nALL {len(curriculum['units'])} STATIC PYODIDE BUNDLE UNITS VERIFIED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
