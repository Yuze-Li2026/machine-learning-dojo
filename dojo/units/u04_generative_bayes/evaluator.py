"""
Unit 04 Evaluator & Real Generative Bayes vs LDA Trace Extractor.
Runs on UCI Wine Cultivar Dataset (ID 109).
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List
import numpy as np

from dojo.dataset_loader import train_test_split


def _nll(y_true: np.ndarray, log_probs: np.ndarray) -> float:
    return float(-np.mean(log_probs[np.arange(len(y_true)), y_true]))


def evaluate(user_mod: Any, load_dataset: Callable[[str], Any], params: Dict[str, Any]) -> Dict[str, Any]:
    ds = load_dataset("uci_wine")
    X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(ds.X, ds.y, test_size=0.3, seed=42, stratify=True)
    mu = np.mean(X_tr_raw, axis=0)
    sd = np.std(X_tr_raw, axis=0)
    X_tr = (X_tr_raw - mu) / sd
    X_te = (X_te_raw - mu) / sd

    lda_reg = float(params.get("lda_reg", 0.02))
    model_view = str(params.get("model_view", "lda"))

    tests: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {}
    trace: Dict[str, Any] | None = None

    # Test 1: log_softmax numerical stability
    ls_ok = False
    try:
        extreme = np.array([[1000.0, 1001.0, 999.0], [-500.0, -502.0, -499.0]])
        lp = user_mod.log_softmax(extreme)
        probs = np.exp(lp)
        assert np.all(np.isfinite(lp)), "log_softmax produced non-finite values"
        assert float(np.max(np.abs(np.sum(probs, axis=1) - 1.0))) < 1e-10, "exp(log_softmax) rows must sum to 1"
        ls_ok = True
        tests.append(
            {
                "id": "log_softmax",
                "name": "log-sum-exp 对数归一化极端数值稳定性校验",
                "passed": True,
                "message": "得分 ±1000 空间无上溢/下溢，概率行和精确等于 1.0。",
            }
        )
    except Exception as e:
        tests.append(
            {
                "id": "log_softmax",
                "name": "log-sum-exp 对数归一化极端数值稳定性校验",
                "passed": False,
                "message": str(e),
            }
        )

    # Test 2: GaussianNaiveBayes on UCI Wine
    gnb_ok = False
    gnb_acc, gnb_nll = 0.0, 0.0
    if ls_ok:
        try:
            gnb = user_mod.GaussianNaiveBayes(var_smoothing=1e-6).fit(X_tr, y_tr)
            lp_te = gnb.predict_log_proba(X_te)
            probs_te = gnb.predict_proba(X_te)
            assert float(np.max(np.abs(np.sum(probs_te, axis=1) - 1.0))) < 1e-8
            gnb_acc = float(np.mean(gnb.predict(X_te) == y_te))
            gnb_nll = _nll(y_te, lp_te)
            assert gnb_acc >= 0.90, f"Expected GNB accuracy >= 90% on UCI Wine, got {gnb_acc:.4f}"
            gnb_ok = True
            tests.append(
                {
                    "id": "gnb_wine",
                    "name": "高斯朴素贝叶斯 UCI Wine 后验概率与准确率校验",
                    "passed": True,
                    "message": f"测试集准确率={gnb_acc * 100:.1f}%, 负对数似然 NLL={gnb_nll:.4f}.",
                }
            )
        except Exception as e:
            tests.append(
                {
                    "id": "gnb_wine",
                    "name": "高斯朴素贝叶斯 UCI Wine 后验概率与准确率校验",
                    "passed": False,
                    "message": str(e),
                }
            )
    else:
        tests.append(
            {
                "id": "gnb_wine",
                "name": "高斯朴素贝叶斯 UCI Wine 后验概率与准确率校验",
                "passed": False,
                "message": "Skipped because log_softmax failed.",
            }
        )

    # Test 3: Shrinkage LDA on UCI Wine + shared covariance symmetry/PSD check
    lda_ok = False
    lda = None
    lda_acc, lda_nll = 0.0, 0.0
    if ls_ok:
        try:
            lda = user_mod.LinearDiscriminantAnalysis(reg=lda_reg).fit(X_tr, y_tr)
            assert lda.cov_ is not None and lda.cov_.shape == (13, 13)
            sym_err = float(np.max(np.abs(lda.cov_ - lda.cov_.T)))
            assert sym_err < 1e-10, f"Pooled covariance must be symmetric (err={sym_err:.2e})"
            eigs = np.linalg.eigvalsh(lda.cov_)
            assert float(np.min(eigs)) > 0.0, "Regularized pooled covariance must be strictly positive definite"

            lp_te = lda.predict_log_proba(X_te)
            lda_acc = float(np.mean(lda.predict(X_te) == y_te))
            lda_nll = _nll(y_te, lp_te)
            assert lda_acc >= 0.94, f"Expected LDA accuracy >= 94% on UCI Wine, got {lda_acc:.4f}"
            lda_ok = True
            tests.append(
                {
                    "id": "lda_wine",
                    "name": "共享协方差 LDA 正定性与 UCI Wine 泛化校验",
                    "passed": True,
                    "message": f"Σ 正定 (λ_min={float(np.min(eigs)):.4f}), 测试集准确率={lda_acc * 100:.1f}%, NLL={lda_nll:.4f}.",
                }
            )
        except Exception as e:
            tests.append(
                {
                    "id": "lda_wine",
                    "name": "共享协方差 LDA 正定性与 UCI Wine 泛化校验",
                    "passed": False,
                    "message": str(e),
                }
            )
    else:
        tests.append(
            {
                "id": "lda_wine",
                "name": "共享协方差 LDA 正定性与 UCI Wine 泛化校验",
                "passed": False,
                "message": "Skipped because log_softmax failed.",
            }
        )

    if gnb_ok and lda_ok and lda is not None:
        # 2D real feature slice: (flavanoids idx=6, proline idx=12)
        f2 = [6, 12]
        m2 = (
            user_mod.LinearDiscriminantAnalysis(reg=lda_reg).fit(X_tr[:, f2], y_tr)
            if model_view == "lda"
            else user_mod.GaussianNaiveBayes().fit(X_tr[:, f2], y_tr)
        )
        x0_lo, x0_hi = float(np.min(X_tr[:, f2[0]]) - 0.5), float(np.max(X_tr[:, f2[0]]) + 0.5)
        x1_lo, x1_hi = float(np.min(X_tr[:, f2[1]]) - 0.5), float(np.max(X_tr[:, f2[1]]) + 0.5)
        gx = np.linspace(x0_lo, x0_hi, 28)
        gy = np.linspace(x1_lo, x1_hi, 28)
        xx, yy = np.meshgrid(gx, gy)
        preds_grid = m2.predict(np.column_stack([xx.ravel(), yy.ravel()])).reshape(len(gy), len(gx))
        cells = [[j0, j1, int(preds_grid[j1, j0])] for j1 in range(len(gy)) for j0 in range(len(gx))]

        def _to_g(val: float, lo: float, hi: float, nb: int) -> float:
            return (val - lo) / (hi - lo) * (nb - 1)

        scatter_by_class = {str(c): [] for c in range(3)}
        for i in range(len(y_te)):
            scatter_by_class[str(int(y_te[i]))].append(
                [
                    round(_to_g(float(X_te[i, f2[0]]), x0_lo, x0_hi, len(gx)), 2),
                    round(_to_g(float(X_te[i, f2[1]]), x1_lo, x1_hi, len(gy)), 2),
                ]
            )

        # Sweep reg from 0.001 to 0.9 to show real covariance shrinkage NLL curve
        reg_grid = [0.001, 0.01, 0.03, 0.06, 0.12, 0.25, 0.45, 0.70, 0.95]
        reg_nll = []
        reg_acc = []
        for r in reg_grid:
            ml = user_mod.LinearDiscriminantAnalysis(reg=r).fit(X_tr, y_tr)
            reg_nll.append(round(_nll(y_te, ml.predict_log_proba(X_te)), 4))
            reg_acc.append(round(float(np.mean(ml.predict(X_te) == y_te)) * 100.0, 2))

        # Pooled correlation heatmap from lda.cov_
        diag_sd = np.sqrt(np.maximum(np.diag(lda.cov_), 1e-12))
        pooled_corr = lda.cov_ / np.outer(diag_sd, diag_sd)
        cov_cells = [
            [c, r, round(float(pooled_corr[r, c]), 3)]
            for r in range(13)
            for c in range(13)
        ]

        metrics = {
            "Gaussian NB 测试准确率": f"{gnb_acc * 100:.1f}%",
            "LDA 测试准确率": f"{lda_acc * 100:.1f}%",
            "Gaussian NB 负对数似然 (NLL)": round(gnb_nll, 4),
            f"LDA 负对数似然 (reg={lda_reg})": round(lda_nll, 4),
        }

        trace = {
            "kind": "generative_bayes_viz",
            "model_view": model_view,
            "lda_reg": lda_reg,
            "feature_pair": [ds.feature_names[f2[0]], ds.feature_names[f2[1]]],
            "grid_x": [round(float(v), 2) for v in gx],
            "grid_y": [round(float(v), 2) for v in gy],
            "partition_cells": cells,
            "scatter_by_class": scatter_by_class,
            "reg_grid": reg_grid,
            "reg_nll": reg_nll,
            "reg_acc": reg_acc,
            "gnb_nll": round(gnb_nll, 4),
            "feature_names": ds.feature_names,
            "pooled_corr_cells": cov_cells,
        }

    return {"tests": tests, "metrics": metrics, "trace": trace}
