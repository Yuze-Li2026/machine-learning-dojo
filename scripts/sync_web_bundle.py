#!/usr/bin/env python3
"""
Builds `public/dojo-bundle/` from the single source of truth in `registry/`,
`datasets/`, and `dojo/` so the Web Studio works identically in BOTH:
  1. Local Native Python mode (via `server/runner_server.py`)
  2. Zero-install Browser Pyodide WASM mode (e.g., GitHub Pages static hosting)
"""
from __future__ import annotations

import base64
import gzip
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dojo import dataset_loader, harness, verifier  # noqa: E402

OUT_DIR = PROJECT_ROOT / "public" / "dojo-bundle"


def build_curriculum_payload() -> dict:
    prov = json.loads((PROJECT_ROOT / "registry" / "provenance.json").read_text(encoding="utf-8"))
    manifest = json.loads((PROJECT_ROOT / "datasets" / "MANIFEST.json").read_text(encoding="utf-8"))
    audit = verifier.verify_all(PROJECT_ROOT)

    datasets_enriched = []
    for ds in manifest["datasets"]:
        ds_entry = dict(ds)
        bundle = dataset_loader.load_dataset(ds["id"])
        ds_entry["preview"] = bundle.preview(5)
        ds_entry["eda"] = bundle.compute_eda()
        datasets_enriched.append(ds_entry)

    units_payload = []
    for meta in harness.discover_units():
        udir = Path(meta["_dir"])
        clean_meta = {k: v for k, v in meta.items() if not k.startswith("_")}
        clean_meta["folder"] = meta["_folder"]
        clean_meta["starter_code"] = (udir / "starter.py").read_text(encoding="utf-8")
        clean_meta["reference_code"] = (udir / "reference.py").read_text(encoding="utf-8")
        units_payload.append(clean_meta)

    return {
        "schema_version": "1.0.0",
        "audit": {
            "ok": audit.ok,
            "checks_passed": audit.checks_passed,
            "errors": audit.errors,
        },
        "provenance": prov,
        "datasets": datasets_enriched,
        "units": units_payload,
    }


def build_py_runtime_payload() -> dict:
    """Package Python evaluator code & raw verified datasets for Pyodide virtual FS."""
    py_files = {
        "dojo/__init__.py": (PROJECT_ROOT / "dojo" / "__init__.py").read_text(encoding="utf-8"),
        "dojo/dataset_loader.py": (PROJECT_ROOT / "dojo" / "dataset_loader.py").read_text(encoding="utf-8"),
        "dojo/harness.py": (PROJECT_ROOT / "dojo" / "harness.py").read_text(encoding="utf-8"),
    }

    for meta in harness.discover_units():
        udir = Path(meta["_dir"])
        folder = meta["_folder"]
        py_files[f"dojo/units/{folder}/unit.json"] = (udir / "unit.json").read_text(encoding="utf-8")
        py_files[f"dojo/units/{folder}/evaluator.py"] = (udir / "evaluator.py").read_text(encoding="utf-8")

    raw_files_b64 = {}
    raw_files_gz_b64 = {}
    raw_dir = PROJECT_ROOT / "datasets" / "raw"
    for fpath in sorted(raw_dir.iterdir()):
        if fpath.is_file():
            raw_bytes = fpath.read_bytes()
            # Compress large plain-text corpora in transit for crisp browser Pyodide loading
            if fpath.suffix == ".txt" and len(raw_bytes) > 100_000:
                raw_files_gz_b64[fpath.name] = base64.b64encode(gzip.compress(raw_bytes, compresslevel=6)).decode(
                    "ascii"
                )
            else:
                raw_files_b64[fpath.name] = base64.b64encode(raw_bytes).decode("ascii")

    return {
        "py_files": py_files,
        "raw_files_b64": raw_files_b64,
        "raw_files_gz_b64": raw_files_gz_b64,
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    curriculum = build_curriculum_payload()
    if not curriculum["audit"]["ok"]:
        print("[ERROR] Provenance audit failed; refusing to emit web bundle:", file=sys.stderr)
        for err in curriculum["audit"]["errors"]:
            print("  -", err, file=sys.stderr)
        return 1

    (OUT_DIR / "curriculum.json").write_text(
        json.dumps(curriculum, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    py_runtime = build_py_runtime_payload()
    (OUT_DIR / "py_runtime.json").write_text(
        json.dumps(py_runtime, ensure_ascii=False), encoding="utf-8"
    )

    c_kb = (OUT_DIR / "curriculum.json").stat().st_size / 1024.0
    p_kb = (OUT_DIR / "py_runtime.json").stat().st_size / 1024.0
    print(f"[sync] Emitted public/dojo-bundle/curriculum.json ({c_kb:.1f} KB)")
    print(f"[sync] Emitted public/dojo-bundle/py_runtime.json ({p_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
