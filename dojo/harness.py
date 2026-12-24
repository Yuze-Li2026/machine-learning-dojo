"""
Unified isolated evaluator & real-computation trace harness.

Executes learner Python code cleanly (in local Python OR browser Pyodide WASM),
runs the unit's `evaluator.py`, captures stdout & exceptions, and returns a
strictly JSON-serializable payload containing test results, quantitative metrics,
and real computation trace tensors for open-source visualization.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import math
import sys
import time
import traceback
import types
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from . import dataset_loader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UNITS_DIR = PROJECT_ROOT / "dojo" / "units"


def discover_units(units_dir: Path = UNITS_DIR) -> List[Dict[str, Any]]:
    """Load all unit metadata ordered by `order`."""
    units = []
    for udir in sorted(units_dir.iterdir()):
        if not udir.is_dir() or udir.name.startswith("_"):
            continue
        meta_path = udir / "unit.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["_dir"] = str(udir)
        meta["_folder"] = udir.name
        units.append(meta)
    units.sort(key=lambda u: u["order"])
    return units


def find_unit_dir(unit_id: str, units_dir: Path = UNITS_DIR) -> Path:
    for meta in discover_units(units_dir):
        if meta["id"] == unit_id or meta["_folder"] == unit_id or f"{meta['order']:02d}" == unit_id:
            return Path(meta["_dir"])
    raise KeyError(f"Unknown unit: {unit_id!r}")


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert NumPy types and non-finite floats into strict JSON-safe primitives."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return round(obj, 6)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return None
        return round(val, 6)
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return str(obj)


def _load_evaluator(eval_path: Path):
    spec = importlib.util.spec_from_file_location(f"dojo_eval_{eval_path.parent.name}", eval_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load evaluator from {eval_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def evaluate_code(
    unit_id: str,
    code: str,
    *,
    units_dir: Path = UNITS_DIR,
    raw_dir: Optional[Path] = None,
    params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute learner Python source code against a unit's real-dataset evaluator."""
    t0 = time.perf_counter()
    udir = find_unit_dir(unit_id, units_dir=units_dir)
    eval_mod = _load_evaluator(udir / "evaluator.py")

    stdout_buf = io.StringIO()
    mod_name = f"learner_{udir.name}"
    user_mod = types.ModuleType(mod_name)
    user_mod.__dict__["__name__"] = mod_name
    sys.modules[mod_name] = user_mod

    try:
        compiled = compile(code, filename=f"{udir.name}/solution.py", mode="exec")
        with contextlib.redirect_stdout(stdout_buf):
            exec(compiled, user_mod.__dict__)
    except Exception:
        sys.modules.pop(mod_name, None)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return _sanitize_json(
            {
                "unit_id": unit_id,
                "passed": False,
                "duration_ms": elapsed_ms,
                "stdout": stdout_buf.getvalue(),
                "error": traceback.format_exc(),
                "tests": [
                    {
                        "id": "syntax_import",
                        "name": "Module Compilation & Execution",
                        "passed": False,
                        "message": "Your Python code raised an exception during load.",
                    }
                ],
                "metrics": {},
                "trace": None,
            }
        )

    def _loader(ds_id: str):
        return dataset_loader.load_dataset(ds_id, raw_dir=raw_dir)

    try:
        with contextlib.redirect_stdout(stdout_buf):
            result = eval_mod.evaluate(user_mod, _loader, params or {})
    except Exception:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return _sanitize_json(
            {
                "unit_id": unit_id,
                "passed": False,
                "duration_ms": elapsed_ms,
                "stdout": stdout_buf.getvalue(),
                "error": traceback.format_exc(),
                "tests": [
                    {
                        "id": "evaluator_runtime",
                        "name": "Evaluator Execution",
                        "passed": False,
                        "message": "Unhandled error while invoking your implementation.",
                    }
                ],
                "metrics": {},
                "trace": None,
            }
        )
    finally:
        sys.modules.pop(mod_name, None)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    tests = result.get("tests", [])
    all_passed = bool(tests) and all(bool(t.get("passed")) for t in tests)

    return _sanitize_json(
        {
            "unit_id": unit_id,
            "passed": all_passed,
            "passed_count": sum(1 for t in tests if t.get("passed")),
            "total_count": len(tests),
            "duration_ms": elapsed_ms,
            "stdout": stdout_buf.getvalue(),
            "error": None,
            "tests": tests,
            "metrics": result.get("metrics", {}),
            "trace": result.get("trace"),
        }
    )
