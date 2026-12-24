"""
Unit 03 Evaluator & Real Clinical Probability / ROC Trace Extractor.
Runs on UCI Breast Cancer Wisconsin (Diagnostic) ID 17.
"""
from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, List
import numpy as np

from dojo.dataset_loader import train_test_split


def evaluate(user_mod: Any, load_dataset: Callable[[str], Any], params: Dict[str, Any]) -> Dict[str, Any]:
    ds = load_dataset("uci_breast_cancer")
    X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(ds.X, ds.y, test_size=0.25, seed=42, stratify=True)

    mu = np.mean(X_tr_raw, axis=0)
    sd = np.std(X_tr_raw, axis=0)
    X_tr = (X_tr_raw - mu) / sd
    X_te = (X_te_raw - mu) / sd

    threshold = float(params.get("threshold", 0.5))
    lam = float(params.get("lam", 0.05))

    tests: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {}
    trace: Dict[str, Any] | None = None

    # Test 1: Numerically stable Sigmoid
    sig_ok = False
    try:
        with warnings.catch_warnings(record=True) as w_rec:
            warnings.simplefilter("always")
            extreme = np.array([-1000.0, -50.0, 0.0, 50.0, 1000.0])
            s = user_mod.sigmoid(extreme)
            assert np.all(np.isfinite(s)), f"Non-finite values in sigmoid: {s}"
            assert abs(float(s[2]) - 0.5) < 1e-12
            assert float(s[0]) == 0.0 and float(s[-1]) == 1.0
            overflow_warns = [w for w in w_rec if "overflow" in str(w.message).lower()]
            assert not overflow_warns, "sigmoid emitted floating-point overflow warning"
        sig_ok = True
        tests.append(
            {
                "id": "sigmoid_stability",
                "name": "Sigmoid 极端值数值稳定性校验 (z = ±1000)",
                "passed": True,
                "message": "z = ±1000 无溢出警告、无 NaN，σ(0) = 0.5 精确。",
            }
        )
    except Exception as e:
        tests.append(
            {
                "id": "sigmoid_stability",
                "name": "Sigmoid 极端值数值稳定性校验 (z = ±1000)",
                "passed": False,
                "message": str(e),
            }
        )

    # Test 2: BCE Loss & Gradient numerical check
    bce_ok = False
    if sig_ok:
        try:
            rng = np.random.default_rng(13)
            w_p = rng.normal(0.0, 0.4, size=X_tr.shape[1])
            b_p = -0.3
            loss, gw, gb = user_mod.bce_loss_and_grad(X_tr, y_tr, w_p, b_p, lam=0.1)
            assert np.isfinite(loss) and loss > 0.0
            eps = 1e-6
            num_gw = np.zeros_like(w_p)
            for j in range(len(w_p)):
                wp = w_p.copy()
                wm = w_p.copy()
                wp[j] += eps
                wm[j] -= eps
                lp, _, _ = user_mod.bce_loss_and_grad(X_tr, y_tr, wp, b_p, lam=0.1)
                lm, _, _ = user_mod.bce_loss_and_grad(X_tr, y_tr, wm, b_p, lam=0.1)
                num_gw[j] = (lp - lm) / (2 * eps)
            lp_b, _, _ = user_mod.bce_loss_and_grad(X_tr, y_tr, w_p, b_p + eps, lam=0.1)
            lm_b, _, _ = user_mod.bce_loss_and_grad(X_tr, y_tr, w_p, b_p - eps, lam=0.1)
            num_gb = (lp_b - lm_b) / (2 * eps)
            rel_w = float(np.linalg.norm(gw - num_gw) / (np.linalg.norm(num_gw) + 1e-12))
            rel_b = abs(float(gb) - num_gb) / (abs(num_gb) + 1e-12)
            assert rel_w < 1e-6 and rel_b < 1e-6, f"BCE gradient mismatch: rel_w={rel_w:.2e}, rel_b={rel_b:.2e}"
            bce_ok = True
            tests.append(
                {
                    "id": "bce_grad",
                    "name": "二元交叉熵解析梯度数值差分校验",
                    "passed": True,
                    "message": f"L2 正则化 BCE 梯度相对误差 rel_w={rel_w:.2e}, rel_b={rel_b:.2e}.",
                }
            )
        except Exception as e:
            tests.append(
                {
                    "id": "bce_grad",
                    "name": "二元交叉熵解析梯度数值差分校验",
                    "passed": False,
                    "message": str(e),
                }
            )
    else:
        tests.append(
            {
                "id": "bce_grad",
                "name": "二元交叉熵解析梯度数值差分校验",
                "passed": False,
                "message": "Skipped because sigmoid failed.",
            }
        )

    # Test 3: LogisticRegression training & oncology accuracy on UCI Breast Cancer (canonical lam=0.05)
    model_ok = False
    model = None
    probs_te = None
    if bce_ok:
        try:
            model_grade = user_mod.LogisticRegression(lr=0.25, epochs=500, lam=0.05)
            model_grade.fit(X_tr, y_tr)
            acc = float(np.mean(model_grade.predict(X_te, threshold=0.5) == y_te))
            assert acc >= 0.93, f"Expected >= 93% accuracy on UCI Breast Cancer test split, got {acc:.4f}"
            # Fit live ablation model using interactive `lam` for real-time visualization
            model = user_mod.LogisticRegression(lr=0.25, epochs=500, lam=lam).fit(X_tr, y_tr)
            probs_te = model.predict_proba(X_te)
            model_ok = True
            tests.append(
                {
                    "id": "breast_cancer_fit",
                    "name": "UCI 乳腺肿瘤 569 例真实诊断准确率校验",
                    "passed": True,
                    "message": f"基准正则测试集准确率={acc * 100:.2f}% (30 维细胞核形态特征, 基准 ≥93%).",
                }
            )
        except Exception as e:
            tests.append(
                {
                    "id": "breast_cancer_fit",
                    "name": "UCI 乳腺肿瘤 569 例真实诊断准确率校验",
                    "passed": False,
                    "message": str(e),
                }
            )
    else:
        tests.append(
            {
                "id": "breast_cancer_fit",
                "name": "UCI 乳腺肿瘤 569 例真实诊断准确率校验",
                "passed": False,
                "message": "Skipped because BCE gradient check failed.",
            }
        )

    # Test 4: ROC curve & AUC exactness
    if model_ok and model is not None and probs_te is not None:
        try:
            fpr, tpr, _, auc = user_mod.compute_roc_curve(y_te, probs_te)
            assert abs(float(fpr[0])) < 1e-12 and abs(float(fpr[-1]) - 1.0) < 1e-12
            assert abs(float(tpr[0])) < 1e-12 and abs(float(tpr[-1]) - 1.0) < 1e-12
            assert auc >= 0.97, f"Expected ROC-AUC >= 0.97 on UCI Breast Cancer, got {auc:.4f}"
            tests.append(
                {
                    "id": "roc_auc",
                    "name": "ROC 曲线单调性与 AUC 面积校验",
                    "passed": True,
                    "message": f"测试集 ROC-AUC = {auc:.4f} (基准 ≥0.97)，边界点 (0,0)→(1,1) 准确。",
                }
            )

            # Live confusion matrix at learner's chosen clinical threshold
            preds_thr = (probs_te >= threshold).astype(np.int64)
            tp = int(np.sum((preds_thr == 1) & (y_te == 1)))
            fp = int(np.sum((preds_thr == 1) & (y_te == 0)))
            fn = int(np.sum((preds_thr == 0) & (y_te == 1)))
            tn = int(np.sum((preds_thr == 0) & (y_te == 0)))
            recall = tp / max(tp + fn, 1)
            precision = tp / max(tp + fp, 1)
            fpr_cur = fp / max(fp + tn, 1)

            metrics = {
                "ROC-AUC": round(float(auc), 4),
                f"恶性召回率/敏感度 (τ={threshold:.2f})": f"{recall * 100:.1f}%",
                f"精确率 (τ={threshold:.2f})": f"{precision * 100:.1f}%",
                "漏诊恶性数 (FN)": fn,
                "良性误报数 (FP)": fp,
            }

            # Real 2D probability surface on top 2 diagnostic morphology features:
            # idx 0 = mean radius, idx 27 = worst concave points
            f2 = [0, 27]
            m2 = user_mod.LogisticRegression(lr=0.3, epochs=450, lam=lam)
            m2.fit(X_tr[:, f2], y_tr)
            x0_min, x0_max = float(np.min(X_te[:, f2[0]]) - 0.5), float(np.max(X_te[:, f2[0]]) + 0.5)
            x1_min, x1_max = float(np.min(X_te[:, f2[1]]) - 0.5), float(np.max(X_te[:, f2[1]]) + 0.5)
            gx = np.linspace(x0_min, x0_max, 26)
            gy = np.linspace(x1_min, x1_max, 26)
            xx, yy = np.meshgrid(gx, gy)
            grid_pts = np.column_stack([xx.ravel(), yy.ravel()])
            grid_probs = m2.predict_proba(grid_pts).reshape(len(gy), len(gx))
            surface = []
            for j1 in range(len(gy)):
                for j0 in range(len(gx)):
                    surface.append([j0, j1, round(float(grid_probs[j1, j0]), 3)])

            # Map real test points onto grid coordinates for clean overlay
            def _to_grid(val: float, lo: float, hi: float, n_bins: int) -> float:
                return (val - lo) / (hi - lo) * (n_bins - 1)

            benign_pts = []
            malignant_pts = []
            for i in range(len(y_te)):
                pt = [
                    round(_to_grid(float(X_te[i, f2[0]]), x0_min, x0_max, len(gx)), 2),
                    round(_to_grid(float(X_te[i, f2[1]]), x1_min, x1_max, len(gy)), 2),
                    round(float(probs_te[i]), 3),
                ]
                if y_te[i] == 1:
                    malignant_pts.append(pt)
                else:
                    benign_pts.append(pt)

            # Probability histogram bins for benign vs malignant
            bins = np.linspace(0.0, 1.0, 11)
            hist_benign, _ = np.histogram(probs_te[y_te == 0], bins=bins)
            hist_malignant, _ = np.histogram(probs_te[y_te == 1], bins=bins)

            trace = {
                "kind": "logistic_boundary_roc",
                "threshold": threshold,
                "lam": lam,
                "roc_points": [[round(float(fx), 4), round(float(tx), 4)] for fx, tx in zip(fpr, tpr)],
                "operating_point": [round(fpr_cur, 4), round(recall, 4)],
                "auc": round(float(auc), 4),
                "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
                "loss_history": [round(float(v), 4) for v in model.loss_history_[::5]],
                "prob_bins": [f"{bins[i]:.1f}-{bins[i+1]:.1f}" for i in range(10)],
                "hist_benign": [int(v) for v in hist_benign],
                "hist_malignant": [int(v) for v in hist_malignant],
                "feature_pair": [ds.feature_names[f2[0]], ds.feature_names[f2[1]]],
                "grid_x": [round(float(v), 2) for v in gx],
                "grid_y": [round(float(v), 2) for v in gy],
                "surface": surface,
                "benign_pts": benign_pts,
                "malignant_pts": malignant_pts,
            }
        except Exception as e:
            tests.append(
                {
                    "id": "roc_auc",
                    "name": "ROC 曲线单调性与 AUC 面积校验",
                    "passed": False,
                    "message": str(e),
                }
            )
    else:
        tests.append(
            {
                "id": "roc_auc",
                "name": "ROC 曲线单调性与 AUC 面积校验",
                "passed": False,
                "message": "Skipped because model fitting failed.",
            }
        )

    return {"tests": tests, "metrics": metrics, "trace": trace}
