"""
Unit 07 Evaluator & Real Margin / Support Vector / RBF Gram Matrix Trace Extractor.
Runs on UCI Breast Cancer Wisconsin (Diagnostic) ID 17.
"""
from __future__ import annotations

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

    C = float(params.get("C", 5.0))
    gamma = float(params.get("gamma", 0.04))

    tests: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {}
    trace: Dict[str, Any] | None = None

    # Test 1: Hinge loss & subgradient numerical check (away from kink)
    hinge_ok = False
    try:
        y_pm = np.where(y_tr == 0, -1.0, 1.0)
        rng = np.random.default_rng(19)
        w_p = rng.normal(0.0, 0.3, size=X_tr.shape[1])
        b_p = 0.2
        loss, gw, gb = user_mod.hinge_loss_and_subgrad(X_tr, y_pm, w_p, b_p, C=4.0)
        eps = 1e-6
        num_gw = np.zeros_like(w_p)
        for j in range(len(w_p)):
            wp = w_p.copy()
            wm = w_p.copy()
            wp[j] += eps
            wm[j] -= eps
            lp, _, _ = user_mod.hinge_loss_and_subgrad(X_tr, y_pm, wp, b_p, C=4.0)
            lm, _, _ = user_mod.hinge_loss_and_subgrad(X_tr, y_pm, wm, b_p, C=4.0)
            num_gw[j] = (lp - lm) / (2 * eps)
        lp_b, _, _ = user_mod.hinge_loss_and_subgrad(X_tr, y_pm, w_p, b_p + eps, C=4.0)
        lm_b, _, _ = user_mod.hinge_loss_and_subgrad(X_tr, y_pm, w_p, b_p - eps, C=4.0)
        num_gb = (lp_b - lm_b) / (2 * eps)
        rel_w = float(np.linalg.norm(gw - num_gw) / (np.linalg.norm(num_gw) + 1e-12))
        rel_b = abs(float(gb) - num_gb) / (abs(num_gb) + 1e-12)
        assert rel_w < 1e-5 and rel_b < 1e-5, f"Hinge subgradient mismatch: rel_w={rel_w:.2e}, rel_b={rel_b:.2e}"
        hinge_ok = True
        tests.append(
            {
                "id": "hinge_subgrad",
                "name": "软间隔合页损失次梯度数值校验",
                "passed": True,
                "message": f"合页次梯度相对误差 rel_w={rel_w:.2e}, rel_b={rel_b:.2e}.",
            }
        )
    except Exception as e:
        tests.append(
            {
                "id": "hinge_subgrad",
                "name": "软间隔合页损失次梯度数值校验",
                "passed": False,
                "message": str(e),
            }
        )

    # Test 2: LinearSVM on UCI Breast Cancer (canonical C=5.0 for grading + live C for metrics)
    lsvm_ok = False
    lsvm_acc = 0.0
    if hinge_ok:
        try:
            lsvm_grade = user_mod.LinearSVM(C=5.0, lr=0.06, epochs=700).fit(X_tr, y_tr)
            grade_lacc = float(np.mean(lsvm_grade.predict(X_te) == y_te))
            assert grade_lacc >= 0.94, f"Expected LinearSVM accuracy >= 94%, got {grade_lacc:.4f}"
            lsvm = lsvm_grade if abs(C - 5.0) < 1e-9 else user_mod.LinearSVM(C=C, lr=0.06, epochs=700).fit(X_tr, y_tr)
            lsvm_acc = float(np.mean(lsvm.predict(X_te) == y_te))
            lsvm_ok = True
            tests.append(
                {
                    "id": "linear_svm",
                    "name": "原问题线性软间隔 SVM 测试集泛化校验",
                    "passed": True,
                    "message": f"基准(C=5)={grade_lacc * 100:.2f}%, 当前(C={C})={lsvm_acc * 100:.2f}%, 几何间隔 2/||w||={2.0 / (np.linalg.norm(lsvm.w_) + 1e-12):.3f}.",
                }
            )
        except Exception as e:
            tests.append(
                {
                    "id": "linear_svm",
                    "name": "原问题线性软间隔 SVM 测试集泛化校验",
                    "passed": False,
                    "message": str(e),
                }
            )
    else:
        tests.append(
            {
                "id": "linear_svm",
                "name": "原问题线性软间隔 SVM 测试集泛化校验",
                "passed": False,
                "message": "Skipped because hinge_loss_and_subgrad failed.",
            }
        )

    # Test 3: RBF Kernel symmetry, PSD & diagonal=1
    kernel_ok = False
    try:
        K_small = user_mod.rbf_kernel(X_tr[:30], X_tr[:30], gamma=0.1)
        assert K_small.shape == (30, 30)
        assert float(np.max(np.abs(K_small - K_small.T))) < 1e-12, "RBF kernel matrix must be symmetric"
        assert float(np.max(np.abs(np.diag(K_small) - 1.0))) < 1e-12, "Diagonal K(x, x) must equal 1.0"
        eigvals = np.linalg.eigvalsh(K_small)
        assert float(np.min(eigvals)) >= -1e-8, f"RBF Gram matrix must be PSD (min eig={np.min(eigvals):.2e})"
        kernel_ok = True
        tests.append(
            {
                "id": "rbf_kernel",
                "name": "高斯 RBF 核矩阵对称性与 Mercer 半正定校验",
                "passed": True,
                "message": f"K = Kᵀ, diag(K)=1, 最小特征值 λ_min={float(np.min(eigvals)):.2e} ≥ 0 (Mercer 正定核).",
            }
        )
    except Exception as e:
        tests.append(
            {
                "id": "rbf_kernel",
                "name": "高斯 RBF 核矩阵对称性与 Mercer 半正定校验",
                "passed": False,
                "message": str(e),
            }
        )

    # Test 4: KernelSVM on UCI Breast Cancer (canonical C=5.0, gamma=0.04 grading + live ablation)
    ksvm_ok = False
    ksvm_acc = 0.0
    if kernel_ok:
        try:
            ksvm_grade = user_mod.KernelSVM(C=5.0, gamma=0.04, lr=0.04, epochs=450).fit(X_tr, y_tr)
            grade_kacc = float(np.mean(ksvm_grade.predict(X_te) == y_te))
            assert grade_kacc >= 0.92, f"Expected KernelSVM accuracy >= 92%, got {grade_kacc:.4f}"
            ksvm = (
                ksvm_grade
                if (abs(C - 5.0) < 1e-9 and abs(gamma - 0.04) < 1e-9)
                else user_mod.KernelSVM(C=C, gamma=gamma, lr=0.04, epochs=450).fit(X_tr, y_tr)
            )
            ksvm_acc = float(np.mean(ksvm.predict(X_te) == y_te))
            ksvm_ok = True
            tests.append(
                {
                    "id": "kernel_svm",
                    "name": "RBF 核 SVM 非线性分类与泛化校验",
                    "passed": True,
                    "message": f"基准(γ=0.04)={grade_kacc * 100:.2f}%, 当前消融(C={C}, γ={gamma})={ksvm_acc * 100:.2f}%.",
                }
            )
        except Exception as e:
            tests.append(
                {
                    "id": "kernel_svm",
                    "name": "RBF 核 SVM 非线性分类与泛化校验",
                    "passed": False,
                    "message": str(e),
                }
            )
    else:
        tests.append(
            {
                "id": "kernel_svm",
                "name": "RBF 核 SVM 非线性分类与泛化校验",
                "passed": False,
                "message": "Skipped because rbf_kernel failed.",
            }
        )

    if lsvm_ok and ksvm_ok:
        # 2D real feature slice for visual margin & support vector inspection:
        # idx 0 = mean radius, idx 1 = mean texture (overlapping non-trivial clinical boundary!)
        f2 = [0, 1]
        X2_tr, X2_te = X_tr[:, f2], X_te[:, f2]
        k2 = user_mod.KernelSVM(C=C, gamma=gamma, lr=0.05, epochs=400)
        k2.fit(X2_tr, y_tr)
        scores_tr = k2.decision_function(X2_tr)
        y_pm_tr = np.where(y_tr == 0, -1.0, 1.0)
        sv_mask = (y_pm_tr * scores_tr) <= 1.05
        n_sv = int(np.sum(sv_mask))

        x0_lo, x0_hi = float(np.min(X2_tr[:, 0]) - 0.4), float(np.max(X2_tr[:, 0]) + 0.4)
        x1_lo, x1_hi = float(np.min(X2_tr[:, 1]) - 0.4), float(np.max(X2_tr[:, 1]) + 0.4)
        gx = np.linspace(x0_lo, x0_hi, 28)
        gy = np.linspace(x1_lo, x1_hi, 28)
        xx, yy = np.meshgrid(gx, gy)
        grid_scores = k2.decision_function(np.column_stack([xx.ravel(), yy.ravel()])).reshape(len(gy), len(gx))
        grid_scores = np.clip(grid_scores, -2.5, 2.5)
        surface = [
            [j0, j1, round(float(grid_scores[j1, j0]), 3)]
            for j1 in range(len(gy))
            for j0 in range(len(gx))
        ]

        def _to_grid(val: float, lo: float, hi: float, nb: int) -> float:
            return (val - lo) / (hi - lo) * (nb - 1)

        benign_pts, malignant_pts, sv_pts = [], [], []
        for i in range(len(y_tr)):
            pt = [
                round(_to_grid(float(X2_tr[i, 0]), x0_lo, x0_hi, len(gx)), 2),
                round(_to_grid(float(X2_tr[i, 1]), x1_lo, x1_hi, len(gy)), 2),
            ]
            if sv_mask[i]:
                sv_pts.append(pt)
            if y_tr[i] == 1:
                malignant_pts.append(pt)
            else:
                benign_pts.append(pt)

        # Real RBF Gram Matrix Heatmap on 36 class-ordered real test patients (18 benign + 18 malignant)
        idx_0 = np.where(y_te == 0)[0][:18]
        idx_1 = np.where(y_te == 1)[0][:18]
        ord_idx = np.concatenate([idx_0, idx_1])
        K_gram = user_mod.rbf_kernel(X_te[ord_idx], X_te[ord_idx], gamma=gamma)
        gram_cells = [
            [j, i, round(float(K_gram[i, j]), 3)]
            for i in range(len(ord_idx))
            for j in range(len(ord_idx))
        ]

        metrics = {
            "LinearSVM 测试集准确率": f"{lsvm_acc * 100:.2f}%",
            "RBF KernelSVM 测试集准确率": f"{ksvm_acc * 100:.2f}%",
            "2D 切片支持向量占比": f"{n_sv} / {len(y_tr)} ({n_sv / len(y_tr) * 100:.1f}%)",
            "当前核参数": f"C={C}, γ={gamma}",
        }

        trace = {
            "kind": "svm_margin_kernel",
            "C": C,
            "gamma": gamma,
            "feature_pair": [ds.feature_names[f2[0]], ds.feature_names[f2[1]]],
            "grid_x": [round(float(v), 2) for v in gx],
            "grid_y": [round(float(v), 2) for v in gy],
            "surface": surface,
            "benign_pts": benign_pts,
            "malignant_pts": malignant_pts,
            "support_vectors": sv_pts,
            "gram_size": len(ord_idx),
            "gram_split_at": len(idx_0),
            "gram_cells": gram_cells,
            "loss_history": [round(float(v), 4) for v in k2.loss_history_[::4]],
        }

    return {"tests": tests, "metrics": metrics, "trace": trace}
