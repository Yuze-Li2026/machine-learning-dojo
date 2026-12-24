#!/usr/bin/env python3
"""
Reproducible fetcher & SHA-256 verifier for all authentic public datasets used
by Machine Learning Dojo.

Every file is downloaded unmodified from its canonical upstream open-source
location (UCI Machine Learning Repository or scikit-learn BSD-3-Clause repo).
"""
from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "raw"
MANIFEST_PATH = ROOT / "MANIFEST.json"

DATASET_CATALOG = [
    {
        "id": "efron_diabetes",
        "name": "Diabetes Clinical Progression (Efron et al., 2004)",
        "domain": "Clinical Medicine / Chronic Disease Prognosis",
        "source_citation": "Efron, B., Hastie, T., Johnstone, I., & Tibshirani, R. (2004). Least Angle Regression. The Annals of Statistics, 32(2), 407-451.",
        "doi": "10.1214/009053604000000067",
        "upstream_repo": "scikit-learn (BSD-3-Clause)",
        "license": "BSD-3-Clause",
        "instances": 442,
        "features": 10,
        "target_description": "Quantitative measure of disease progression one year after baseline",
        "feature_names": ["age", "sex", "bmi", "bp", "s1_tc", "s2_ldl", "s3_hdl", "s4_tch", "s5_ltg", "s6_glu"],
        "files": [
            {
                "filename": "diabetes_data_raw.csv.gz",
                "url": "https://raw.githubusercontent.com/scikit-learn/scikit-learn/main/sklearn/datasets/data/diabetes_data_raw.csv.gz",
            },
            {
                "filename": "diabetes_target.csv.gz",
                "url": "https://raw.githubusercontent.com/scikit-learn/scikit-learn/main/sklearn/datasets/data/diabetes_target.csv.gz",
            },
        ],
    },
    {
        "id": "uci_breast_cancer",
        "name": "Breast Cancer Wisconsin (Diagnostic) — UCI ID 17",
        "domain": "Oncology / Cytopathology Diagnostic Support",
        "source_citation": "Wolberg, W. H., Street, W. N., & Mangasarian, O. L. (1995). Breast cancer diagnosis and prognosis via linear programming. Operations Research, 43(4), 570-577.",
        "doi": "10.24432/C5DW2B",
        "uci_id": 17,
        "upstream_repo": "UCI ML Repository / scikit-learn",
        "license": "CC BY 4.0 / BSD-3-Clause",
        "instances": 569,
        "features": 30,
        "target_description": "Binary tumor diagnosis (0 = malignant, 1 = benign in raw file; mapped cleanly to 1 = malignant risk in clinical tasks)",
        "files": [
            {
                "filename": "breast_cancer.csv",
                "url": "https://raw.githubusercontent.com/scikit-learn/scikit-learn/main/sklearn/datasets/data/breast_cancer.csv",
            }
        ],
    },
    {
        "id": "uci_wine",
        "name": "Wine Cultivar Chemical Analysis — UCI ID 109",
        "domain": "Food & Beverage Provenance Auditing",
        "source_citation": "Aeberhard, S., & Forina, M. (1992). Wine [Dataset]. UCI Machine Learning Repository; Aeberhard, Coomans, & De Vel (1994), Pattern Recognition, 27(8), 1065-1077.",
        "doi": "10.24432/C5PC7J",
        "uci_id": 109,
        "upstream_repo": "UCI ML Repository / scikit-learn",
        "license": "CC BY 4.0 / BSD-3-Clause",
        "instances": 178,
        "features": 13,
        "target_description": "Three Italian wine cultivars (classes 0, 1, 2) grown in the same region",
        "files": [
            {
                "filename": "wine_data.csv",
                "url": "https://raw.githubusercontent.com/scikit-learn/scikit-learn/main/sklearn/datasets/data/wine_data.csv",
            }
        ],
    },
    {
        "id": "uci_wine_quality_red",
        "name": "Wine Quality (Red Vinho Verde) — UCI ID 186",
        "domain": "Industrial Quality Control & Sensory Modeling",
        "source_citation": "Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). Modeling wine preferences by data mining from physicochemical properties. Decision Support Systems, 47(4), 547-553.",
        "doi": "10.24432/C56S3T",
        "paper_doi": "10.1016/j.dss.2009.05.016",
        "uci_id": 186,
        "upstream_repo": "UCI Machine Learning Repository",
        "license": "CC BY 4.0",
        "instances": 1599,
        "features": 11,
        "target_description": "Sensory quality score (median of >=3 wine expert evaluations, scale 0-10)",
        "files": [
            {
                "filename": "winequality-red.csv",
                "url": "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv",
            }
        ],
    },
    {
        "id": "uci_digits",
        "name": "Optical Recognition of Handwritten Digits — UCI ID 80",
        "domain": "Postal OCR & Computer Vision Representation Learning",
        "source_citation": "Alpaydin, E., & Kaynak, C. (1998). Optical Recognition of Handwritten Digits [Dataset]. UCI Machine Learning Repository (NIST bitmaps, Bogazici University).",
        "uci_id": 80,
        "upstream_repo": "UCI ML Repository / scikit-learn",
        "license": "CC BY 4.0 / BSD-3-Clause",
        "instances": 1797,
        "features": 64,
        "target_description": "Handwritten digit class (0 through 9) encoded as 8x8 integer pixel intensities (0..16)",
        "files": [
            {
                "filename": "digits.csv.gz",
                "url": "https://raw.githubusercontent.com/scikit-learn/scikit-learn/main/sklearn/datasets/data/digits.csv.gz",
            }
        ],
    },
    {
        "id": "tiny_shakespeare",
        "name": "Tiny Shakespeare Corpus (Public Domain Dramatic Works)",
        "domain": "Natural Language Processing / Autoregressive Language Modeling",
        "source_citation": "William Shakespeare (Public Domain dramatic works, ~1590-1613), curated as the canonical character-level language modeling benchmark by Andrej Karpathy (char-rnn / nanoGPT, MIT).",
        "upstream_repo": "karpathy/char-rnn (Public Domain Text / MIT Repo)",
        "license": "Public Domain (Text)",
        "instances": 40000,
        "features": 65,
        "target_description": "Next-character prediction over 1,115,394 real English dramatic characters (vocabulary size 65)",
        "files": [
            {
                "filename": "tinyshakespeare_input.txt",
                "url": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
            }
        ],
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch_bytes_with_retry(url: str, retries: int = 3) -> bytes:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "MachineLearningDojo/1.0 (+https://github.com/)"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.read()
        except Exception as exc:
            last_err = exc
            print(f"        retry {attempt}/{retries} after error: {exc}")
    assert last_err is not None
    raise last_err


def download_all(update_manifest: bool = True, force: bool = False) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest_datasets = []

    for ds in DATASET_CATALOG:
        ds_copy = dict(ds)
        file_entries = []
        for fmeta in ds["files"]:
            dest = RAW_DIR / fmeta["filename"]
            if dest.exists() and dest.stat().st_size > 0 and not force:
                data = dest.read_bytes()
                digest = sha256_file(dest)
                print(f"[cache] {fmeta['filename']} ({len(data):,} bytes) sha256={digest[:16]}...")
            else:
                print(f"[fetch] {fmeta['filename']} <- {fmeta['url']}")
                data = _fetch_bytes_with_retry(fmeta["url"], retries=3)
                dest.write_bytes(data)
                digest = sha256_file(dest)
                print(f"        ok ({len(data):,} bytes) sha256={digest[:16]}...")
            file_entries.append(
                {
                    "filename": fmeta["filename"],
                    "url": fmeta["url"],
                    "bytes": len(data),
                    "sha256": digest,
                }
            )
        ds_copy["files"] = file_entries
        manifest_datasets.append(ds_copy)

    if update_manifest:
        manifest = {
            "schema_version": "1.0.0",
            "policy": "Unmodified real public datasets downloaded directly from official UCI ML Repository and scikit-learn BSD-3-Clause sources.",
            "datasets": manifest_datasets,
        }
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\n[manifest] Wrote verified checksums to {MANIFEST_PATH}")


def verify_all() -> bool:
    if not MANIFEST_PATH.exists():
        print("[ERROR] MANIFEST.json does not exist.", file=sys.stderr)
        return False
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    all_ok = True
    for ds in manifest["datasets"]:
        for fmeta in ds["files"]:
            path = RAW_DIR / fmeta["filename"]
            if not path.exists():
                print(f"[FAIL] Missing dataset file: {path}", file=sys.stderr)
                all_ok = False
                continue
            actual = sha256_file(path)
            if actual != fmeta["sha256"]:
                print(
                    f"[FAIL] SHA-256 mismatch for {fmeta['filename']}: expected {fmeta['sha256']}, got {actual}",
                    file=sys.stderr,
                )
                all_ok = False
            else:
                print(f"[OK]   {fmeta['filename']} ({fmeta['bytes']:,} bytes) sha256={actual[:16]}...")
    return all_ok


if __name__ == "__main__":
    if "--verify" in sys.argv:
        ok = verify_all()
        sys.exit(0 if ok else 1)
    download_all(update_manifest=True)
