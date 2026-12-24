"""
Unit 02 Evaluator & Real Regularization Path Trace Extractor.
Reproduces Efron et al. (2004) real Diabetes regularization paths.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List
import numpy as np

from dojo.dataset_loader import train_test_split


def evaluate(user_mod: Any, load_dataset: Callable[[str], Any], params: Dict[str, Any]) -> Dict[str, Any]:
    ds = load_dataset("efron_diabetes")
    X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(ds.X, ds.y, test_size=0.2, seed=42)

    mu = np.mean(X_tr_raw, axis=0)
    sd = np.std(X_tr_raw, axis=0)
    X_tr = (X_tr_raw - mu) / sd
    X_te = (X_te_raw - mu) / sd

    selected_lam = float(params.get("selected_lam", 5.0))
    tests: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {}
    trace: Dict[str, Any] | None = None

    # Test 1: Soft-thresholding operator
    soft_ok = False
    try:
        assert abs(user_mod.soft_threshold(5.0, 2.0) - 3.0) < 1e-12
        assert abs(user_mod.soft_threshold(-5.0, 2.0) - (-3.0)) < 1e-12
        assert abs(user_mod.soft_threshold(1.5, 2.0)) < 1e-12
        assert abs(user_mod.soft_threshold(-1.5, 2.0)) < 1e-12
        soft_ok = True
        tests.append(
            {
                "id": "soft_threshold",
                "name": "软阈值算子 S(z, γ) 精确性校验",
                "passed": True,
                "message": "正区、负区与死区 [-γ, γ] 软收缩行为全部精确通过。",
            }
        )
    except Exception as e:
        tests.append(
            {
                "id": "soft_threshold",
                "name": "软阈值算子 S(z, γ) 精确性校验",
                "passed": False,
                "message": str(e),
            }
        )

    # Test 2: Ridge regression optimality & shrinkage
    ridge_ok = False
    try:
        w_r0, b_r0 = user_mod.fit_ridge(X_tr, y_tr, lam=1e-6)
        w_r1, b_r1 = user_mod.fit_ridge(X_tr, y_tr, lam=0.5)
        # Check stationarity: (1/n) X^T (Xw + b - y) + lam * w = 0
        grad_r1 = (X_tr.T @ (X_tr @ w_r1 + b_r1 - y_tr)) / len(y_tr) + 0.5 * w_r1
        err_r1 = float(np.linalg.norm(grad_r1))
        assert err_r1 < 1e-8, f"Ridge optimality gradient norm = {err_r1:.2e} (should be ~0)"
        assert np.linalg.norm(w_r1) < np.linalg.norm(w_r0), "Ridge must shrink ||w||_2 as lambda grows"
        assert abs(b_r1 - float(np.mean(y_tr))) < 1e-6, "Intercept b must NOT be shrunk by L2 penalty"
        ridge_ok = True
        tests.append(
            {
                "id": "ridge_opt",
                "name": "Ridge 闭式解一阶最优性与截距免惩罚校验",
                "passed": True,
                "message": f"一阶平稳条件残差={err_r1:.2e}, ||w(0.5)||₂={np.linalg.norm(w_r1):.2f} < ||w(0)||₂={np.linalg.norm(w_r0):.2f}.",
            }
        )
    except Exception as e:
        tests.append(
            {
                "id": "ridge_opt",
                "name": "Ridge 闭式解一阶最优性与截距免惩罚校验",
                "passed": False,
                "message": str(e),
            }
        )

    # Test 3: Coordinate Descent Lasso KKT verification & genuine sparsity
    lasso_ok = False
    try:
        lam_kkt = 6.0
        w_l, b_l = user_mod.fit_lasso_cd(X_tr, y_tr, lam=lam_kkt, max_iter=2000, tol=1e-8)
        resid = y_tr - (X_tr @ w_l + b_l)
        corr = (X_tr.T @ resid) / len(y_tr)
        kkt_viol = 0.0
        for j in range(len(w_l)):
            if abs(w_l[j]) > 1e-7:
                kkt_viol = max(kkt_viol, abs(corr[j] - lam_kkt * np.sign(w_l[j])))
            else:
                kkt_viol = max(kkt_viol, max(0.0, abs(corr[j]) - lam_kkt))
        assert kkt_viol < 1e-3, f"Lasso KKT optimality violation = {kkt_viol:.4e}"
        nnz = int(np.sum(np.abs(w_l) > 1e-6))
        assert 1 <= nnz < X_tr.shape[1], f"Expected strict sparsity at lam={lam_kkt}, got {nnz}/{X_tr.shape[1]} non-zeros"
        lasso_ok = True
        tests.append(
            {
                "id": "lasso_kkt",
                "name": "Lasso 坐标下降 KKT 最优性与稀疏筛选校验",
                "passed": True,
                "message": f"KKT 最大违背={kkt_viol:.2e} (<1e-3), λ={lam_kkt} 时自动筛选出 {nnz}/10 项核心指标。",
            }
        )
    except Exception as e:
        tests.append(
            {
                "id": "lasso_kkt",
                "name": "Lasso 坐标下降 KKT 最优性与稀疏筛选校验",
                "passed": False,
                "message": str(e),
            }
        )

    # Test 4: Leakage-free K-Fold CV
    cv_ok = False
    if ridge_ok and lasso_ok:
        try:
            cv_lam1 = user_mod.kfold_cv_mse(X_tr_raw, y_tr, lambda Xf, yf: user_mod.fit_lasso_cd(Xf, yf, 1.0), k=5)
            cv_lam40 = user_mod.kfold_cv_mse(X_tr_raw, y_tr, lambda Xf, yf: user_mod.fit_lasso_cd(Xf, yf, 40.0), k=5)
            assert np.isfinite(cv_lam1) and cv_lam1 < cv_lam40, (
                f"Expected reasonable lambda CV MSE ({cv_lam1:.1f}) < over-regularized ({cv_lam40:.1f})"
            )
            cv_ok = True
            tests.append(
                {
                    "id": "kfold_cv",
                    "name": "无泄漏 5 折交叉验证模型选择",
                    "passed": True,
                    "message": f"5-Fold CV MSE(λ=1)={cv_lam1:.1f} vs 过正则化 MSE(λ=40)={cv_lam40:.1f}.",
                }
            )
        except Exception as e:
            tests.append(
                {
                    "id": "kfold_cv",
                    "name": "无泄漏 5 折交叉验证模型选择",
                    "passed": False,
                    "message": str(e),
                }
            )
    else:
        tests.append(
            {
                "id": "kfold_cv",
                "name": "无泄漏 5 折交叉验证模型选择",
                "passed": False,
                "message": "Skipped because Ridge or Lasso failed.",
            }
        )

    # Real computation trace: Efron et al. (2004) Lasso & Ridge Regularization Paths + CV U-curve
    if ridge_ok and lasso_ok and cv_ok:
        lam_grid = np.geomspace(0.05, 55.0, 26)
        lasso_paths = {name: [] for name in ds.feature_names}
        ridge_paths = {name: [] for name in ds.feature_names}
        train_mse_lasso = []
        cv_mse_lasso = []
        nnz_curve = []

        for lam in lam_grid:
            wl, bl = user_mod.fit_lasso_cd(X_tr, y_tr, lam=float(lam), max_iter=1000, tol=1e-6)
            wr, _ = user_mod.fit_ridge(X_tr, y_tr, lam=float(lam) * 0.05)
            for j, name in enumerate(ds.feature_names):
                lasso_paths[name].append(round(float(wl[j]), 3))
                ridge_paths[name].append(round(float(wr[j]), 3))
            tr_mse = float(np.mean((y_tr - (X_tr @ wl + bl)) ** 2))
            cv_mse = float(
                user_mod.kfold_cv_mse(
                    X_tr_raw, y_tr, lambda Xf, yf, _l=float(lam): user_mod.fit_lasso_cd(Xf, yf, _l, max_iter=600), k=5
                )
            )
            train_mse_lasso.append(round(tr_mse, 2))
            cv_mse_lasso.append(round(cv_mse, 2))
            nnz_curve.append(int(np.sum(np.abs(wl) > 1e-5)))

        best_idx = int(np.argmin(cv_mse_lasso))
        best_lam = float(lam_grid[best_idx])
        w_best, b_best = user_mod.fit_lasso_cd(X_tr, y_tr, lam=best_lam, max_iter=1500, tol=1e-7)
        test_mse_best = float(np.mean((y_te - (X_te @ w_best + b_best)) ** 2))

        w_sel_lasso, _ = user_mod.fit_lasso_cd(X_tr, y_tr, lam=selected_lam, max_iter=1500, tol=1e-7)
        w_sel_ridge, _ = user_mod.fit_ridge(X_tr, y_tr, lam=selected_lam * 0.05)

        corr_s1_s2 = float(np.corrcoef(ds.X[:, 4], ds.X[:, 5])[0, 1])

        metrics = {
            "CV 最优 Lasso λ*": round(best_lam, 3),
            "最优模型测试集 RMSE": round(float(np.sqrt(test_mse_best)), 3),
            f"λ={selected_lam} 保留指标数": f"{int(np.sum(np.abs(w_sel_lasso) > 1e-5))} / 10",
            "血清共线性 r(s1_tc, s2_ldl)": round(corr_s1_s2, 3),
        }

        trace = {
            "kind": "regularization_path",
            "selected_lam": selected_lam,
            "best_lam": round(best_lam, 3),
            "lambdas": [round(float(l), 3) for l in lam_grid],
            "features": ds.feature_names,
            "lasso_paths": lasso_paths,
            "ridge_paths": ridge_paths,
            "train_mse": train_mse_lasso,
            "cv_mse": cv_mse_lasso,
            "nnz_curve": nnz_curve,
            "snapshot_weights": [
                {
                    "feature": name,
                    "lasso": round(float(wl), 3),
                    "ridge": round(float(wr), 3),
                }
                for name, wl, wr in zip(ds.feature_names, w_sel_lasso, w_sel_ridge)
            ],
        }

    return {"tests": tests, "metrics": metrics, "trace": trace}
