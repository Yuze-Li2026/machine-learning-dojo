"""
Unit 01 Evaluator & Real Computation Trace Extractor.
Runs on Efron et al. (2004) Diabetes Clinical Dataset.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List
import numpy as np

from dojo.dataset_loader import train_test_split


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / ss_tot


def evaluate(user_mod: Any, load_dataset: Callable[[str], Any], params: Dict[str, Any]) -> Dict[str, Any]:
    ds = load_dataset("efron_diabetes")
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(ds.X, ds.y, test_size=0.2, seed=42)

    lr = float(params.get("lr", 0.15))
    epochs = int(params.get("epochs", 80))

    tests: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {}
    trace: Dict[str, Any] | None = None

    # Test 1: StandardScaler
    scaler_ok = False
    X_train = None
    X_test = None
    try:
        scaler = user_mod.StandardScaler()
        X_train = scaler.fit_transform(X_train_raw)
        X_test = scaler.transform(X_test_raw)
        mean_err = float(np.max(np.abs(np.mean(X_train, axis=0))))
        std_err = float(np.max(np.abs(np.std(X_train, axis=0) - 1.0)))
        assert X_train.shape == X_train_raw.shape, "Transformed train shape mismatch"
        assert X_test.shape == X_test_raw.shape, "Transformed test shape mismatch"
        assert mean_err < 1e-8 and std_err < 1e-8, f"Expected zero mean & unit std (err={mean_err:.2e}, {std_err:.2e})"
        # Check no leakage: test mean should NOT be forced to 0
        test_mean_norm = float(np.linalg.norm(np.mean(X_test, axis=0)))
        assert test_mean_norm > 1e-3, "StandardScaler must use train statistics when transforming test set"
        scaler_ok = True
        tests.append(
            {
                "id": "standard_scaler",
                "name": "StandardScaler（训练集无泄漏标准化）",
                "passed": True,
                "message": f"max|mean|={mean_err:.1e}, max|std-1|={std_err:.1e}, test transform verified.",
            }
        )
    except Exception as e:
        tests.append(
            {
                "id": "standard_scaler",
                "name": "StandardScaler（训练集无泄漏标准化）",
                "passed": False,
                "message": str(e),
            }
        )

    # Test 2: Analytical gradient check vs central finite differences
    grad_ok = False
    if scaler_ok and X_train is not None:
        try:
            rng = np.random.default_rng(7)
            w_probe = rng.normal(0.0, 5.0, size=X_train.shape[1])
            b_probe = 12.5
            loss, grad_w, grad_b = user_mod.mse_loss_and_grad(X_train, y_train, w_probe, b_probe)

            eps = 1e-6
            num_grad_w = np.zeros_like(w_probe)
            for j in range(len(w_probe)):
                wp = w_probe.copy()
                wm = w_probe.copy()
                wp[j] += eps
                wm[j] -= eps
                lp, _, _ = user_mod.mse_loss_and_grad(X_train, y_train, wp, b_probe)
                lm, _, _ = user_mod.mse_loss_and_grad(X_train, y_train, wm, b_probe)
                num_grad_w[j] = (lp - lm) / (2 * eps)
            lp_b, _, _ = user_mod.mse_loss_and_grad(X_train, y_train, w_probe, b_probe + eps)
            lm_b, _, _ = user_mod.mse_loss_and_grad(X_train, y_train, w_probe, b_probe - eps)
            num_grad_b = (lp_b - lm_b) / (2 * eps)

            rel_w = float(np.linalg.norm(grad_w - num_grad_w) / (np.linalg.norm(num_grad_w) + 1e-12))
            rel_b = abs(float(grad_b) - num_grad_b) / (abs(num_grad_b) + 1e-12)
            assert rel_w < 1e-6 and rel_b < 1e-6, f"Gradient mismatch: rel_w={rel_w:.2e}, rel_b={rel_b:.2e}"
            grad_ok = True
            tests.append(
                {
                    "id": "grad_check",
                    "name": "解析梯度中心差分数值校验",
                    "passed": True,
                    "message": f"解析梯度与数值差分误差 rel_w={rel_w:.2e}, rel_b={rel_b:.2e} (< 1e-6).",
                }
            )
        except Exception as e:
            tests.append(
                {
                    "id": "grad_check",
                    "name": "解析梯度中心差分数值校验",
                    "passed": False,
                    "message": str(e),
                }
            )
    else:
        tests.append(
            {
                "id": "grad_check",
                "name": "解析梯度中心差分数值校验",
                "passed": False,
                "message": "Skipped because StandardScaler failed.",
            }
        )

    # Test 3: Normal Equation exact optimality
    normal_ok = False
    w_ols = None
    b_ols = 0.0
    if scaler_ok and X_train is not None:
        try:
            w_ols, b_ols = user_mod.fit_normal_equation(X_train, y_train)
            assert w_ols.shape == (X_train.shape[1],), f"Expected w shape {(X_train.shape[1],)}, got {w_ols.shape}"
            if grad_ok:
                _, gw_opt, gb_opt = user_mod.mse_loss_and_grad(X_train, y_train, w_ols, b_ols)
                opt_norm = float(np.linalg.norm(gw_opt) + abs(gb_opt))
                assert opt_norm < 1e-7, f"Normal equation gradient norm should be ~0, got {opt_norm:.2e}"
            normal_ok = True
            tests.append(
                {
                    "id": "normal_equation",
                    "name": "正规方程闭式最优性校验 (∇J = 0)",
                    "passed": True,
                    "message": "闭式解精确满足一阶最优性条件 ∇J(w*, b*) = 0.",
                }
            )
        except Exception as e:
            tests.append(
                {
                    "id": "normal_equation",
                    "name": "正规方程闭式最优性校验 (∇J = 0)",
                    "passed": False,
                    "message": str(e),
                }
            )
    else:
        tests.append(
            {
                "id": "normal_equation",
                "name": "正规方程闭式最优性校验 (∇J = 0)",
                "passed": False,
                "message": "Skipped because StandardScaler failed.",
            }
        )

    # Test 4: Batch Gradient Descent convergence & parity with Normal Equation + Real Clinical Test R²
    if scaler_ok and grad_ok and normal_ok and X_train is not None and X_test is not None and w_ols is not None:
        try:
            # Note: collinear serum features (s1_tc, s2_ldl) create a condition number ~400+,
            # so 5,000 steps at lr=0.2 resolves even the smallest eigenvector to match OLS tightly.
            gd_conv = user_mod.fit_gradient_descent(X_train, y_train, lr=0.2, epochs=5000)
            w_gd = np.asarray(gd_conv["w"], dtype=np.float64)
            b_gd = float(gd_conv["b"])
            hist = [float(v) for v in gd_conv["loss_history"]]
            ols_loss, _, _ = user_mod.mse_loss_and_grad(X_train, y_train, w_ols, b_ols)
            assert hist[-1] < hist[0] * 0.25, "GD loss did not decrease sufficiently"
            loss_gap = abs(hist[-1] - ols_loss)
            param_diff = float(np.linalg.norm(w_gd - w_ols))
            assert loss_gap < 0.05 and param_diff < 1.0, (
                f"GD did not converge closely to OLS (loss_gap={loss_gap:.4f}, ||w_gd - w_ols||={param_diff:.3f})"
            )

            y_pred_test = X_test @ w_gd + b_gd
            test_mse = float(np.mean((y_test - y_pred_test) ** 2))
            test_r2 = _r2_score(y_test, y_pred_test)
            assert test_r2 > 0.35, f"Expected test R² > 0.35 on Efron diabetes split, got {test_r2:.4f}"

            tests.append(
                {
                    "id": "gd_convergence",
                    "name": "批量梯度下降收敛与测试集临床泛化",
                    "passed": True,
                    "message": f"||w_GD - w_OLS||={param_diff:.4f}, Test RMSE={np.sqrt(test_mse):.2f}, Test R²={test_r2:.4f}.",
                }
            )

            # Compute real condition numbers before & after scaling
            cond_raw = float(np.linalg.cond(X_train_raw.T @ X_train_raw))
            cond_std = float(np.linalg.cond(X_train.T @ X_train))

            metrics = {
                "Test RMSE (病情进展误差)": round(float(np.sqrt(test_mse)), 3),
                "Test R² (解释方差比)": round(test_r2, 4),
                "||w_GD - w_OLS||₂": round(param_diff, 4),
                "原始特征条件数 κ(XᵀX)": round(cond_raw, 1),
                "标准化后条件数 κ(XᵀX)": round(cond_std, 2),
            }

            # Real Computation Trace for interactive visualizer using learner's lr & epochs
            # 1) Full 10D GD curve with learner's interactive lr/epochs
            gd_live = user_mod.fit_gradient_descent(X_train, y_train, lr=lr, epochs=epochs)
            live_loss = [float(v) for v in gd_live["loss_history"]]

            # 2) Real 2D slice (bmi idx=2, s5_ltg idx=8) loss contour + exact GD trajectory
            f_idx = [2, 8]
            X2 = X_train[:, f_idx]
            y_centered = y_train - np.mean(y_train)
            w2_opt, _ = user_mod.fit_normal_equation(X2, y_centered)
            gd_2d = user_mod.fit_gradient_descent(X2, y_centered, lr=lr, epochs=epochs)
            traj_2d = [[float(wt[0]), float(wt[1])] for wt in gd_2d["w_history"]]

            # Build real 2D loss surface grid around trajectory & optimum
            all_w0 = [p[0] for p in traj_2d] + [float(w2_opt[0]), 0.0]
            all_w1 = [p[1] for p in traj_2d] + [float(w2_opt[1]), 0.0]
            lo0, hi0 = min(min(all_w0) - 10.0, -15.0), max(max(all_w0) + 10.0, 65.0)
            lo1, hi1 = min(min(all_w1) - 10.0, -15.0), max(max(all_w1) + 10.0, 65.0)
            # Clamp extreme divergence so grid stays readable
            lo0, hi0 = max(lo0, -80.0), min(hi0, 120.0)
            lo1, hi1 = max(lo1, -80.0), min(hi1, 120.0)
            g0 = np.linspace(lo0, hi0, 28)
            g1 = np.linspace(lo1, hi1, 28)
            grid_vals = []
            for j1, v1 in enumerate(g1):
                for j0, v0 in enumerate(g0):
                    lv, _, _ = user_mod.mse_loss_and_grad(X2, y_centered, np.array([v0, v1]), 0.0)
                    grid_vals.append([j0, j1, round(float(lv), 2)])

            # 3) Real predictions vs true & residuals on held-out test set
            y_live_pred = X_test @ np.asarray(gd_live["w"], dtype=np.float64) + float(gd_live["b"])
            residuals = [
                {"y_true": round(float(yt), 2), "y_pred": round(float(yp), 2), "residual": round(float(yt - yp), 2)}
                for yt, yp in zip(y_test, y_live_pred)
            ]

            trace = {
                "kind": "linear_regression_contour",
                "params": {"lr": lr, "epochs": epochs},
                "feature_pair": [ds.feature_names[f_idx[0]], ds.feature_names[f_idx[1]]],
                "grid_x": [round(float(v), 2) for v in g0],
                "grid_y": [round(float(v), 2) for v in g1],
                "contour_cells": grid_vals,
                "trajectory": traj_2d,
                "optimum_2d": [round(float(w2_opt[0]), 3), round(float(w2_opt[1]), 3)],
                "loss_history": live_loss,
                "weights_comparison": [
                    {
                        "feature": name,
                        "ols": round(float(wo), 3),
                        "gd": round(float(wg), 3),
                    }
                    for name, wo, wg in zip(ds.feature_names, w_ols, gd_live["w"])
                ],
                "residuals": residuals,
                "conditioning": {"raw_cond": round(cond_raw, 1), "scaled_cond": round(cond_std, 2)},
            }
        except Exception as e:
            tests.append(
                {
                    "id": "gd_convergence",
                    "name": "批量梯度下降收敛与测试集临床泛化",
                    "passed": False,
                    "message": str(e),
                }
            )
    else:
        tests.append(
            {
                "id": "gd_convergence",
                "name": "批量梯度下降收敛与测试集临床泛化",
                "passed": False,
                "message": "Skipped due to earlier test failure.",
            }
        )

    return {"tests": tests, "metrics": metrics, "trace": trace}
