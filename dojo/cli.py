"""
Rustlings-inspired Terminal CLI for Machine Learning Dojo.

Commands:
  python dojo.py list                         List all progressive task units
  python dojo.py info <unit>                  Show primary readings, equations, and business brief
  python dojo.py init <unit>                  Copy unit starter template into .dojo_workspace/
  python dojo.py test <unit> [--reference]    Evaluate workspace file (or reference solution)
  python dojo.py check-all                    Verify all reference implementations pass 100% tests
  python dojo.py verify-provenance            Audit provenance.json, dataset SHA-256 & all units
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import harness, link_checker, verifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = PROJECT_ROOT / ".dojo_workspace"


def cmd_list(_args: argparse.Namespace) -> int:
    units = harness.discover_units()
    print("\nMachine Learning Dojo — Progressive Curriculum\n" + "=" * 72)
    current_stage = None
    for u in units:
        if u["stage"] != current_stage:
            current_stage = u["stage"]
            print(f"\n[{current_stage}]")
        ds = u.get("dataset_id") or "analytical-corpus"
        print(f"  {u['order']:02d}. {u['id']:<22} {u['title']}  (dataset: {ds})")
    print()
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    udir = harness.find_unit_dir(args.unit)
    meta = json.loads((udir / "unit.json").read_text(encoding="utf-8"))
    prov = json.loads((PROJECT_ROOT / "registry" / "provenance.json").read_text(encoding="utf-8"))
    src_map = {s["id"]: s for s in prov["sources"]}

    print(f"\nUnit {meta['order']:02d}: {meta['title']} — {meta['subtitle']}")
    print("=" * 72)
    print(f"Stage:    {meta['stage']}")
    print(f"Scenario: {meta['business_scenario']['title']}")
    print(f"          {meta['business_scenario']['problem']}\n")
    print("Primary Authoritative Readings:")
    for r in meta["primary_readings"]:
        s = src_map[r["source_id"]]
        print(f"  - {s['title']} ({s['year']}) | {r['section']}")
        print(f"    URL: {s['url']}  [{s['license']}]")
    print("\nReading Checkpoints:")
    for i, cp in enumerate(meta["reading_checkpoints"], 1):
        print(f"  {i}. {cp}")
    print()
    return 0


def cmd_init(args: argparse.Namespace) -> int:
    udir = harness.find_unit_dir(args.unit)
    meta = json.loads((udir / "unit.json").read_text(encoding="utf-8"))
    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
    dest = WORKSPACE_DIR / f"{meta['id']}.py"
    if dest.exists() and not args.force:
        print(f"[skip] {dest} already exists (use --force to overwrite).")
        return 0
    dest.write_text((udir / "starter.py").read_text(encoding="utf-8"), encoding="utf-8")
    print(f"[init] Created workspace file: {dest}")
    print(f"       Run `python dojo.py test {meta['id']}` after implementing the core algorithm.")
    return 0


def cmd_test(args: argparse.Namespace) -> int:
    udir = harness.find_unit_dir(args.unit)
    meta = json.loads((udir / "unit.json").read_text(encoding="utf-8"))
    if args.reference:
        src_path = udir / "reference.py"
    elif args.file:
        src_path = Path(args.file)
    else:
        src_path = WORKSPACE_DIR / f"{meta['id']}.py"
        if not src_path.exists():
            print(f"[info] Workspace file not found at {src_path}. Run `python dojo.py init {meta['id']}` first.")
            return 1

    code = src_path.read_text(encoding="utf-8")
    res = harness.evaluate_code(meta["id"], code)

    status = "PASS" if res["passed"] else "FAIL"
    print(f"\n[{status}] Unit {meta['order']:02d}: {meta['title']} ({res['duration_ms']:.1f} ms)")
    print("-" * 72)
    for t in res["tests"]:
        mark = "OK  " if t["passed"] else "FAIL"
        print(f"  [{mark}] {t['name']}: {t['message']}")
    if res.get("metrics"):
        print("\nReal-Dataset Metrics:")
        for k, v in res["metrics"].items():
            print(f"  - {k}: {v}")
    if res.get("error"):
        print("\nTraceback:\n" + res["error"])
    print()
    return 0 if res["passed"] else 1


def cmd_check_all(_args: argparse.Namespace) -> int:
    units = harness.discover_units()
    all_ok = True
    print("\nRunning full reference verification across all curriculum units...\n" + "=" * 72)
    for u in units:
        udir = Path(u["_dir"])
        code = (udir / "reference.py").read_text(encoding="utf-8")
        res = harness.evaluate_code(u["id"], code)
        mark = "PASS" if res["passed"] else "FAIL"
        trace_ok = res.get("trace") is not None
        print(
            f"  [{mark}] {u['order']:02d} {u['id']:<22} "
            f"tests={res.get('passed_count', 0)}/{res.get('total_count', 0)} "
            f"trace={'yes' if trace_ok else 'NO'} "
            f"({res['duration_ms']:.1f} ms)"
        )
        if not res["passed"] or not trace_ok:
            all_ok = False
            for t in res["tests"]:
                if not t["passed"]:
                    print(f"         -> FAIL {t['name']}: {t['message']}")
            if res.get("error"):
                print(res["error"])
    print("=" * 72)
    print("ALL UNITS PASSED!" if all_ok else "SOME UNITS FAILED!")
    return 0 if all_ok else 1


def cmd_verify_provenance(_args: argparse.Namespace) -> int:
    report = verifier.verify_all()
    print(f"\nProvenance & Dataset Integrity Audit ({report.checks_passed} checks passed)")
    print("=" * 72)
    for err in report.errors:
        print(f"  [ERROR] {err}")
    for warn in report.warnings:
        print(f"  [WARN]  {warn}")
    if report.ok:
        print("  [OK] Registry metadata, local dataset SHA-256 digests, and unit citation references checked.\n  Source contents, legal permissions, and claims still require independent review.")
    print()
    return 0 if report.ok else 1


def cmd_check_links(_args: argparse.Namespace) -> int:
    print("\nProbing live HTTP reachability for all provenance & dataset URLs...\n" + "=" * 72)
    res = link_checker.check_all_links()
    for row in res["results"]:
        tag = "OK  " if row["note"] == "ok" else ("WAF " if row["note"] == "live_waf_protected" else "FAIL")
        print(f"  [{tag}] {row['status']:>3}  {row['label']:<42} {row['url']}")
    print("=" * 72)
    print(f"Summary: {res['live_count']}/{res['total']} URLs reachable.")
    return 0 if res["ok"] else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="dojo.py", description="Machine Learning Dojo CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List all curriculum units").set_defaults(func=cmd_list)

    p_info = sub.add_parser("info", help="Show primary readings and brief for a unit")
    p_info.add_argument("unit", help="Unit ID or number (e.g., 01 or linear-regression)")
    p_info.set_defaults(func=cmd_info)

    p_init = sub.add_parser("init", help="Initialize starter file in .dojo_workspace/")
    p_init.add_argument("unit")
    p_init.add_argument("--force", action="store_true")
    p_init.set_defaults(func=cmd_init)

    p_test = sub.add_parser("test", help="Run automated tests & real-dataset verification")
    p_test.add_argument("unit")
    p_test.add_argument("--reference", action="store_true", help="Evaluate the verified reference solution")
    p_test.add_argument("--file", help="Path to a custom Python solution file")
    p_test.set_defaults(func=cmd_test)

    sub.add_parser("check-all", help="Verify all reference implementations & traces").set_defaults(func=cmd_check_all)
    sub.add_parser("verify-provenance", help="Audit provenance registry & dataset SHA-256 checksums").set_defaults(
        func=cmd_verify_provenance
    )
    sub.add_parser("check-links", help="Probe live HTTP reachability of all curated source & dataset URLs").set_defaults(
        func=cmd_check_links
    )

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
