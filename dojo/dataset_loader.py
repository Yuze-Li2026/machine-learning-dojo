"""
Pure-stdlib + NumPy dataset loader for authentic public datasets in Machine Learning Dojo.

Runs identically in native local Python and inside browser Pyodide WebAssembly.
Zero synthetic datasets: all arrays are parsed directly from verified files in `datasets/raw/`.
"""
from __future__ import annotations

import csv
import gzip
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

DEFAULT_RAW_DIR = Path(__file__).resolve().parent.parent / "datasets" / "raw"

DIABETES_FEATURES = [
    "age",
    "sex",
    "bmi",
    "bp",
    "s1_tc",
    "s2_ldl",
    "s3_hdl",
    "s4_tch",
    "s5_ltg",
    "s6_glu",
]

BREAST_CANCER_FEATURES = [
    "mean radius",
    "mean texture",
    "mean perimeter",
    "mean area",
    "mean smoothness",
    "mean compactness",
    "mean concavity",
    "mean concave points",
    "mean symmetry",
    "mean fractal dimension",
    "radius error",
    "texture error",
    "perimeter error",
    "area error",
    "smoothness error",
    "compactness error",
    "concavity error",
    "concave points error",
    "symmetry error",
    "fractal dimension error",
    "worst radius",
    "worst texture",
    "worst perimeter",
    "worst area",
    "worst smoothness",
    "worst compactness",
    "worst concavity",
    "worst concave points",
    "worst symmetry",
    "worst fractal dimension",
]

WINE_FEATURES = [
    "alcohol",
    "malic_acid",
    "ash",
    "alcalinity_of_ash",
    "magnesium",
    "total_phenols",
    "flavanoids",
    "nonflavanoid_phenols",
    "proanthocyanins",
    "color_intensity",
    "hue",
    "od280_od315",
    "proline",
]


@dataclass
class DatasetBundle:
    id: str
    X: np.ndarray
    y: np.ndarray
    feature_names: List[str]
    target_names: Optional[List[str]] = None

    def preview(self, n: int = 5) -> Dict[str, object]:
        rows = []
        limit = min(n, self.X.shape[0])
        max_cols = min(8, self.X.shape[1])
        for i in range(limit):
            row = [round(float(v), 4) for v in self.X[i, :max_cols]]
            rows.append({"features": row, "target": round(float(self.y[i]), 4)})
        return {
            "id": self.id,
            "n_samples": int(self.X.shape[0]),
            "n_features": int(self.X.shape[1]),
            "shown_features": self.feature_names[:max_cols],
            "truncated_columns": self.X.shape[1] > max_cols,
            "target_names": self.target_names,
            "rows": rows,
        }

    def compute_eda(self) -> Dict[str, object]:
        """Compute authentic statistical EDA summaries & Pearson correlation matrix from raw data."""
        X = np.asarray(self.X, dtype=np.float64)
        y = np.asarray(self.y, dtype=np.float64)
        n, d = X.shape

        # Choose up to 12 most informative features (highest variance) for readable EDA tables & corr matrix
        stds = np.std(X, axis=0)
        if d <= 12:
            sel_idx = list(range(d))
        else:
            # Keep original order among top-12 highest-std features
            top12 = sorted(np.argsort(-stds)[:12].tolist())
            sel_idx = top12

        feature_stats = []
        for j in sel_idx:
            col = X[:, j]
            mu = float(np.mean(col))
            sd = float(np.std(col))
            skew = float(np.mean(((col - mu) / sd) ** 3)) if sd > 1e-12 else 0.0
            corr_y = float(np.corrcoef(col, y)[0, 1]) if sd > 1e-12 and float(np.std(y)) > 1e-12 else 0.0
            feature_stats.append(
                {
                    "name": self.feature_names[j],
                    "mean": round(mu, 3),
                    "std": round(sd, 3),
                    "min": round(float(np.min(col)), 3),
                    "median": round(float(np.median(col)), 3),
                    "max": round(float(np.max(col)), 3),
                    "skew": round(skew, 2),
                    "corr_y": round(corr_y, 3),
                }
            )

        X_sel = X[:, sel_idx]
        sel_names = [self.feature_names[j] for j in sel_idx]
        corr_mat = np.corrcoef(X_sel, rowvar=False)
        corr_mat = np.nan_to_num(corr_mat, nan=0.0)
        corr_cells = [
            [c, r, round(float(corr_mat[r, c]), 3)]
            for r in range(len(sel_idx))
            for c in range(len(sel_idx))
        ]

        # Target summary: class counts for discrete targets, quantiles for continuous targets
        target_summary: Dict[str, object]
        if self.target_names is not None:
            vals, cnts = np.unique(self.y.astype(np.int64), return_counts=True)
            target_summary = {
                "kind": "classification",
                "classes": [
                    {
                        "label": self.target_names[int(v)] if int(v) < len(self.target_names) else str(int(v)),
                        "count": int(c),
                        "ratio": round(float(c) / n * 100.0, 1),
                    }
                    for v, c in zip(vals, cnts)
                ],
            }
        else:
            target_summary = {
                "kind": "regression",
                "mean": round(float(np.mean(y)), 3),
                "std": round(float(np.std(y)), 3),
                "min": round(float(np.min(y)), 3),
                "q25": round(float(np.quantile(y, 0.25)), 3),
                "median": round(float(np.median(y)), 3),
                "q75": round(float(np.quantile(y, 0.75)), 3),
                "max": round(float(np.max(y)), 3),
            }

        # Check conditioning of raw design matrix
        try:
            cond_raw = float(np.linalg.cond(X))
        except Exception:
            cond_raw = float("inf")

        return {
            "n_samples": int(n),
            "n_features": int(d),
            "raw_condition_number": round(cond_raw, 1) if np.isfinite(cond_raw) and cond_raw < 1e12 else None,
            "feature_stats": feature_stats,
            "corr_features": sel_names,
            "corr_cells": corr_cells,
            "target_summary": target_summary,
        }


def train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    seed: int = 42,
    stratify: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic NumPy-only train/test split (optionally stratified for classification)."""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    if not stratify:
        idx = rng.permutation(n)
        n_test = max(1, int(round(n * test_size)))
        test_idx = idx[:n_test]
        train_idx = idx[n_test:]
    else:
        train_parts = []
        test_parts = []
        for cls in np.unique(y):
            cls_idx = np.where(y == cls)[0]
            rng.shuffle(cls_idx)
            n_test = max(1, int(round(len(cls_idx) * test_size)))
            test_parts.append(cls_idx[:n_test])
            train_parts.append(cls_idx[n_test:])
        train_idx = np.concatenate(train_parts)
        test_idx = np.concatenate(test_parts)
        rng.shuffle(train_idx)
        rng.shuffle(test_idx)
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def load_dataset(dataset_id: str, raw_dir: Optional[Path] = None) -> DatasetBundle:
    """Load an authentic verified dataset by manifest ID."""
    base = Path(raw_dir) if raw_dir is not None else DEFAULT_RAW_DIR

    if dataset_id == "efron_diabetes":
        with gzip.open(base / "diabetes_data_raw.csv.gz", "rt", encoding="utf-8") as fx:
            X = np.loadtxt(fx, dtype=np.float64)
        with gzip.open(base / "diabetes_target.csv.gz", "rt", encoding="utf-8") as fy:
            y = np.loadtxt(fy, dtype=np.float64)
        return DatasetBundle(
            id=dataset_id,
            X=X,
            y=y,
            feature_names=list(DIABETES_FEATURES),
        )

    if dataset_id == "uci_breast_cancer":
        with (base / "breast_cancer.csv").open("r", encoding="utf-8") as fh:
            reader = csv.reader(fh)
            _header = next(reader)  # 569,30,malignant,benign
            rows = [[float(v) for v in r] for r in reader if r]
        arr = np.asarray(rows, dtype=np.float64)
        X = arr[:, :-1]
        # Raw UCI/sklearn encoding: 0 = malignant, 1 = benign.
        # In clinical risk modeling, positive class (1) = malignant tumor.
        y = (arr[:, -1] == 0).astype(np.int64)
        return DatasetBundle(
            id=dataset_id,
            X=X,
            y=y,
            feature_names=list(BREAST_CANCER_FEATURES),
            target_names=["benign (0)", "malignant (1)"],
        )

    if dataset_id == "uci_wine":
        with (base / "wine_data.csv").open("r", encoding="utf-8") as fh:
            reader = csv.reader(fh)
            _header = next(reader)  # 178,13,class_0,class_1,class_2
            rows = [[float(v) for v in r] for r in reader if r]
        arr = np.asarray(rows, dtype=np.float64)
        return DatasetBundle(
            id=dataset_id,
            X=arr[:, :-1],
            y=arr[:, -1].astype(np.int64),
            feature_names=list(WINE_FEATURES),
            target_names=["Cultivar 0", "Cultivar 1", "Cultivar 2"],
        )

    if dataset_id == "uci_wine_quality_red":
        with (base / "winequality-red.csv").open("r", encoding="utf-8") as fh:
            reader = csv.reader(fh, delimiter=";")
            header = [h.strip().strip('"') for h in next(reader)]
            rows = [[float(v) for v in r] for r in reader if r]
        arr = np.asarray(rows, dtype=np.float64)
        return DatasetBundle(
            id=dataset_id,
            X=arr[:, :-1],
            y=arr[:, -1],
            feature_names=header[:-1],
        )

    if dataset_id == "uci_digits":
        with gzip.open(base / "digits.csv.gz", "rt", encoding="utf-8") as fh:
            arr = np.loadtxt(fh, delimiter=",", dtype=np.float64)
        X = arr[:, :-1]
        y = arr[:, -1].astype(np.int64)
        feature_names = [f"px_{r}_{c}" for r in range(8) for c in range(8)]
        return DatasetBundle(
            id=dataset_id,
            X=X,
            y=y,
            feature_names=feature_names,
            target_names=[str(d) for d in range(10)],
        )

    if dataset_id == "tiny_shakespeare":
        text = (base / "tinyshakespeare_input.txt").read_text(encoding="utf-8")
        vocab = sorted(set(text))
        ch_to_i = {ch: i for i, ch in enumerate(vocab)}
        ids = np.array([ch_to_i[ch] for ch in text], dtype=np.int64)
        # Provide numeric window view for unified DatasetBundle compatibility + raw text attribute
        n_win = min(40000, len(ids) - 16)
        X = np.lib.stride_tricks.sliding_window_view(ids[: n_win + 16], 16)[:n_win].astype(np.float64)
        y = ids[16 : 16 + n_win].astype(np.int64)
        bundle = DatasetBundle(
            id=dataset_id,
            X=X,
            y=y,
            feature_names=[f"tok_{i}" for i in range(16)],
            target_names=None,
        )
        bundle.raw_text = text  # type: ignore[attr-defined]
        bundle.vocab = vocab  # type: ignore[attr-defined]
        return bundle

    raise KeyError(f"Unknown dataset_id: {dataset_id!r}")
