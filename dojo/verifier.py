"""
Automated local metadata & integrity checks for Machine Learning Dojo.

Enforces CONTENT_POLICY.md mechanically:
1. Validates `registry/provenance.json` schema and uniqueness.
2. Verifies SHA-256 cryptographic checksums for every dataset in `datasets/MANIFEST.json`.
3. Audits every unit under `dojo/units/` ensuring all citations, formulas, and datasets
   refer to registered sources and locally hashed dataset files.\nThese checks do not verify source contents, license validity, or upstream authenticity.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Set

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class AuditReport:
    ok: bool = True
    checks_passed: int = 0
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def fail(self, msg: str) -> None:
        self.ok = False
        self.errors.append(msg)

    def pass_check(self) -> None:
        self.checks_passed += 1


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_all(root: Path = PROJECT_ROOT) -> AuditReport:
    report = AuditReport()

    # 1. Verify registry/provenance.json
    prov_path = root / "registry" / "provenance.json"
    if not prov_path.exists():
        report.fail(f"Missing provenance registry: {prov_path}")
        return report

    prov_data = json.loads(prov_path.read_text(encoding="utf-8"))
    source_ids: Set[str] = set()
    for src in prov_data.get("sources", []):
        sid = src.get("id")
        if not sid:
            report.fail("Source entry missing 'id'.")
            continue
        if sid in source_ids:
            report.fail(f"Duplicate source id in provenance.json: {sid}")
        source_ids.add(sid)
        for req_key in ("kind", "title", "authors", "year", "url", "license"):
            if not src.get(req_key):
                report.fail(f"Source '{sid}' missing required field '{req_key}'.")
        url = src.get("url", "")
        if not (url.startswith("https://") or url.startswith("http://")):
            report.fail(f"Source '{sid}' has invalid URL: {url}")
    if source_ids:
        report.pass_check()

    # 2. Verify datasets/MANIFEST.json & SHA-256 digests
    manifest_path = root / "datasets" / "MANIFEST.json"
    raw_dir = root / "datasets" / "raw"
    dataset_ids: Set[str] = set()
    if not manifest_path.exists():
        report.fail(f"Missing dataset manifest: {manifest_path}")
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for ds in manifest.get("datasets", []):
            did = ds.get("id")
            if not did:
                report.fail("Dataset entry missing 'id'.")
                continue
            dataset_ids.add(did)
            for req_key in ("name", "source_citation", "license", "files"):
                if not ds.get(req_key):
                    report.fail(f"Dataset '{did}' missing field '{req_key}'.")
            for fmeta in ds.get("files", []):
                fpath = raw_dir / fmeta["filename"]
                if not fpath.exists():
                    report.fail(f"Dataset '{did}' file missing: {fpath}")
                else:
                    actual = _sha256(fpath)
                    if actual != fmeta.get("sha256"):
                        report.fail(
                            f"Dataset '{did}' file '{fmeta['filename']}' SHA-256 mismatch "
                            f"(expected {fmeta.get('sha256')}, got {actual})."
                        )
                    else:
                        report.pass_check()

    # 3. Verify all units in dojo/units/
    units_dir = root / "dojo" / "units"
    if not units_dir.exists():
        report.fail(f"Missing units directory: {units_dir}")
        return report

    unit_folders = sorted([p for p in units_dir.iterdir() if p.is_dir() and not p.name.startswith("_")])
    if not unit_folders:
        report.fail("No curriculum units found under dojo/units/.")
        return report

    seen_unit_ids: Set[str] = set()
    for udir in unit_folders:
        for req_file in ("unit.json", "starter.py", "reference.py", "evaluator.py"):
            if not (udir / req_file).exists():
                report.fail(f"Unit directory '{udir.name}' missing required file '{req_file}'.")

        unit_json_path = udir / "unit.json"
        if not unit_json_path.exists():
            continue
        meta = json.loads(unit_json_path.read_text(encoding="utf-8"))
        uid = meta.get("id")
        if not uid:
            report.fail(f"'{udir.name}/unit.json' missing 'id'.")
            continue
        if uid in seen_unit_ids:
            report.fail(f"Duplicate unit id: {uid}")
        seen_unit_ids.add(uid)

        for req_field in (
            "order",
            "stage",
            "title",
            "subtitle",
            "business_scenario",
            "primary_readings",
            "canonical_equations",
            "derivation_steps",
            "complexity",
            "industrial_pitfalls",
            "reading_checkpoints",
            "research_questions",
            "visualizer",
        ):
            if not meta.get(req_field):
                report.fail(f"Unit '{uid}' missing required metadata field '{req_field}'.")

        # Validate dataset provenance reference
        ds_id = meta.get("dataset_id")
        if ds_id not in dataset_ids:
            report.fail(f"Unit '{uid}' references unknown dataset_id '{ds_id}'.")

        # Validate every reading source reference (including >= 2 open-access freely readable sources!)
        readings = meta.get("primary_readings", [])
        if len(readings) < 2:
            report.fail(f"Unit '{uid}' must cite at least 2 primary authoritative sources.")
        open_ids: Set[str] = set()
        src_by_id = {s["id"]: s for s in prov_data.get("sources", [])}
        for r in readings:
            sid = r.get("source_id")
            if sid not in source_ids:
                report.fail(f"Unit '{uid}' reading cites unknown source_id '{sid}'.")
            else:
                lic = str(src_by_id[sid].get("license", "")).lower()
                if any(tok in lic for tok in ("free", "open", "cc by", "mit", "bsd", "public domain", "arxiv", "jmlr")):
                    open_ids.add(sid)
            if not r.get("section"):
                report.fail(f"Unit '{uid}' reading for '{sid}' must specify exact section/chapter anchor.")
        if len(open_ids) < 2:
            report.fail(f"Unit '{uid}' must include at least 2 freely open-access primary sources (found {len(open_ids)} distinct declared sources).")

        # Validate every canonical equation citation
        for eq in meta.get("canonical_equations", []):
            sid = eq.get("source_id")
            if sid not in source_ids:
                report.fail(f"Unit '{uid}' equation '{eq.get('label')}' cites unknown source_id '{sid}'.")

        report.pass_check()

    return report
