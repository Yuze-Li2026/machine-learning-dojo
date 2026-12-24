"""
Unit 14 Evaluator & Real Calibration / Permutation / Shapley Trace Extractor.
Runs on UCI Breast Cancer Wisconsin (Diagnostic) ID 17.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List
import numpy as np

from dojo.dataset_loader import train_test_split


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z))


def _fit_clinical_classifier(X_tr: np.ndarray, y_tr: np.ndarray) -> tuple:
    # Clean L2-regularized logistic model on top-10 diagnostic clinical features for fast crisp SHAP
    w = np.zeros(X_tr.shape[1], dtype=np.float64)
    b = 0.0
    n = len(y_tr)
    for _ in range(400):
        logits = X_tr @ w + b
        probs = _sigmoid(logits)
        diff = probs - y_tr
        w -= 0.25 * ((X_tr.T @ diff) / n + 0.02 * w)
        b -= 0.25 * float(np.mean(diff))
    return w, b


def _nll_from_logits(logits: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.logaddexp(0.0, logits) - y * logits))


def evaluate(user_mod: Any, load_dataset: Callable[[str], Any], params: Dict[str, Any]) -> Dict[str, Any]:
    ds = load_dataset("uci_breast_cancer")
    # Select 10 canonical mean nuclear morphology features (indices 0..9) for crisp clinical interpretability
    feat_names = ds.feature_names[:10]
    X_all = ds.X[:, :10]
    y_all = ds.y

    # Strict 3-way split: Train (55%) / Calibration Val (20%) / Held-out Test (25%)
    X_dev, X_te_raw, y_dev, y_te = train_test_split(X_all, y_all, test_size=0.25, seed=42, stratify=True)
    X_tr_raw, X_val_raw, y_tr, y_val = train_test_split(X_dev, y_dev, test_size=0.28, seed=7, stratify=True)

    mu = np.mean(X_tr_raw, axis=0)
    sd = np.std(X_tr_raw, axis=0)
    X_tr = (X_tr_raw - mu) / sd
    X_val = (X_val_raw - mu) / sd
    X_te = (X_te_raw - mu) / sd

    overconf_scale = float(params.get("overconf_scale", 3.5))
    patient_idx = int(params.get("patient_idx", 2)) % len(X_te)

    w_base, b_base = _fit_clinical_classifier(X_tr, y_tr)
    # Overconfident logits (resembling modern uncalibrated deep networks per Guo et al. 2017)
    logits_val = overconf_scale * (X_val @ w_base + b_base)
    logits_te = overconf_scale * (X_te @ w_base + b_base)

    tests: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {}
    trace: Dict[str, Any] | None = None

    # Test 1: ECE & Brier Score exactness
    ece_ok = False
    try:
        y_p = np.array([0, 0, 1, 1])
        p_perfect = np.array([0.0, 0.0, 1.0, 1.0])
        p_wrong = np.array([0.9, 0.9, 0.1, 0.1])
        ece0, br0, _ = user_mod.expected_calibration_error(y_p, p_perfect, n_bins=5)
        ece1, br1, _ = user_mod.expected_calibration_error(y_p, p_wrong, n_bins=5)
        assert abs(ece0) < 1e-12 and abs(br0) < 1e-12
        assert abs(ece1 - 0.9) < 1e-10 and abs(br1 - 0.81) < 1e-10
        ece_ok = True
        tests.append(
            {
                "id": "ece_brier",
                "name": "期望校准误差 (ECE) 与 Brier 评分公式校验",
                "passed": True,
                "message": "完美校准 ECE=0/Brier=0，过度自信错判 ECE=0.90/Brier=0.81 精确。",
            }
        )
    except Exception as e:
        tests.append(
            {
                "id": "ece_brier",
                "name": "期望校准误差 (ECE) 与 Brier 评分公式校验",
                "passed": False,
                "message": str(e),
            }
        )

    # Test 2: Temperature Scaling reduces NLL & ECE while strictly preserving accuracy/order
    # Verify algorithm correctness at canonical 3.5x overconfidence, then run live interactive `overconf_scale`
    cal_ok = False
    ts = None
    ece_before = brier_before = ece_after = brier_after = nll_before = nll_after = 0.0
    bins_before: List[Dict[str, float]] = []
    bins_after: List[Dict[str, float]] = []
    if ece_ok:
        try:
            z_val_canon = 3.5 * (X_val @ w_base + b_base)
            z_te_canon = 3.5 * (X_te @ w_base + b_base)
            ts_grade = user_mod.TemperatureScaling().fit(z_val_canon, y_val)
            assert ts_grade.T_ > 1.2, f"Expected T* > 1.2 for 3.5x overconfident logits, got T={ts_grade.T_:.3f}"
            nll_c_before = _nll_from_logits(z_te_canon, y_te)
            nll_c_after = _nll_from_logits(z_te_canon / ts_grade.T_, y_te)
            assert nll_c_after < nll_c_before * 0.85, (
                f"Expected calibrated NLL ({nll_c_after:.4f}) << raw NLL ({nll_c_before:.4f})"
            )

            # Live ablation calibration at learner's interactive `overconf_scale`
            probs_raw_te = _sigmoid(logits_te)
            ece_before, brier_before, bins_before = user_mod.expected_calibration_error(y_te, probs_raw_te, n_bins=8)
            nll_before = _nll_from_logits(logits_te, y_te)
            ts = user_mod.TemperatureScaling().fit(logits_val, y_val)
            probs_cal_te = ts.predict_proba(logits_te)
            ece_after, brier_after, bins_after = user_mod.expected_calibration_error(y_te, probs_cal_te, n_bins=8)
            nll_after = _nll_from_logits(logits_te / ts.T_, y_te)

            acc_raw = float(np.mean((probs_raw_te >= 0.5) == y_te))
            acc_cal = float(np.mean((probs_cal_te >= 0.5) == y_te))
            assert abs(acc_raw - acc_cal) < 1e-12, "Temperature scaling MUST preserve exact classification accuracy"
            cal_ok = True
            tests.append(
                {
                    "id": "temp_scaling",
                    "name": "Guo (2017) 温度缩放校准保序性与 NLL/ECE 压降校验",
                    "passed": True,
                    "message": f"当前(α={overconf_scale}) 最优 T*={ts.T_:.2f} | NLL: {nll_before:.3f}→{nll_after:.3f} | ECE: {ece_before:.3f}→{ece_after:.3f} (准确率不变={acc_cal * 100:.1f}%).",
                }
            )
        except Exception as e:
            tests.append(
                {
                    "id": "temp_scaling",
                    "name": "Guo (2017) 温度缩放校准保序性与 NLL/ECE 压降校验",
                    "passed": False,
                    "message": str(e),
                }
            )
    else:
        tests.append(
            {
                "id": "temp_scaling",
                "name": "Guo (2017) 温度缩放校准保序性与 NLL/ECE 压降校验",
                "passed": False,
                "message": "Skipped because ECE failed.",
            }
        )

    # Test 3: Permutation Feature Importance on held-out test split
    perm_ok = False
    perm_means = perm_stds = None
    if cal_ok and ts is not None:
        try:
            def _acc_score(Xm: np.ndarray, ym: np.ndarray) -> float:
                p = ts.predict_proba(overconf_scale * (Xm @ w_base + b_base))
                return float(np.mean((p >= 0.5) == ym))

            perm_means, perm_stds = user_mod.permutation_importance(_acc_score, X_te, y_te, n_repeats=14, seed=42)
            assert perm_means.shape == (10,) and perm_stds.shape == (10,)
            assert float(np.max(perm_means)) > 0.02, "Expected top clinical feature permutation drop > 2%"
            perm_ok = True
            top_f = feat_names[int(np.argmax(perm_means))]
            tests.append(
                {
                    "id": "perm_importance",
                    "name": "模型无关置换特征重要性 (Permutation Importance) 校验",
                    "passed": True,
                    "message": f"最具泛化贡献特征为 '{top_f}' (置换准确率跌幅={float(np.max(perm_means)) * 100:.1f}%).",
                }
            )
        except Exception as e:
            tests.append(
                {
                    "id": "perm_importance",
                    "name": "模型无关置换特征重要性 (Permutation Importance) 校验",
                    "passed": False,
                    "message": str(e),
                }
            )
    else:
        tests.append(
            {
                "id": "perm_importance",
                "name": "模型无关置换特征重要性 (Permutation Importance) 校验",
                "passed": False,
                "message": "Skipped because TemperatureScaling failed.",
            }
        )

    # Test 4: Local Shapley Values Efficiency Axiom (Local Accuracy)
    if perm_ok and ts is not None and perm_means is not None and perm_stds is not None:
        try:
            def _cal_prob_fn(Xm: np.ndarray) -> np.ndarray:
                return ts.predict_proba(overconf_scale * (Xm @ w_base + b_base))

            x_pat = X_te[patient_idx]
            fx = float(_cal_prob_fn(x_pat[None, :])[0])
            base_val, phi = user_mod.shapley_local_attribution(_cal_prob_fn, X_tr, x_pat, n_samples=120, seed=42)
            assert phi.shape == (10,)
            eff_err = abs(base_val + float(np.sum(phi)) - fx)
            assert eff_err < 1e-6, f"Shapley Local Accuracy axiom violated: |E[f] + sum(phi) - f(x)| = {eff_err:.2e}"
            tests.append(
                {
                    "id": "shapley_efficiency",
                    "name": "Shapley 个案归因效率公理 (E[f] + Σφ = f(x)) 精确校验",
                    "passed": True,
                    "message": f"基线={base_val:.4f} + Σφ={float(np.sum(phi)):+.4f} = {fx:.4f} (效率公理误差={eff_err:.1e}).",
                }
            )

            # Temperature convex NLL landscape curve
            t_grid = np.linspace(0.5, max(6.0, ts.T_ * 1.8), 28)
            t_nll = [round(_nll_from_logits(logits_val / float(t), y_val), 4) for t in t_grid]

            perm_rows = sorted(
                [
                    {
                        "feature": name,
                        "mean": round(float(m) * 100.0, 2),
                        "std": round(float(s) * 100.0, 2),
                    }
                    for name, m, s in zip(feat_names, perm_means, perm_stds)
                ],
                key=lambda r: r["mean"],
                reverse=True,
            )

            shap_rows = sorted(
                [
                    {
                        "feature": name,
                        "phi": round(float(v), 4),
                        "raw_value": round(float(X_te_raw[patient_idx, j]), 3),
                    }
                    for j, (name, v) in enumerate(zip(feat_names, phi))
                ],
                key=lambda r: abs(r["phi"]),
                reverse=True,
            )

            metrics = {
                "校准最优温度 T*": round(float(ts.T_), 3),
                "ECE (校准前 → 后)": f"{ece_before:.3f} → {ece_after:.3f}",
                "Brier (校准前 → 后)": f"{brier_before:.3f} → {brier_after:.3f}",
                f"病例 #{patient_idx} 恶性概率": f"{fx * 100:.1f}% (真实={'恶性' if y_te[patient_idx] == 1 else '良性'})",
            }

            trace = {
                "kind": "calibration_shap_viz",
                "overconf_scale": overconf_scale,
                "optimal_T": round(float(ts.T_), 3),
                "ece_before": round(ece_before, 4),
                "ece_after": round(ece_after, 4),
                "bins_before": bins_before,
                "bins_after": bins_after,
                "t_grid": [round(float(t), 2) for t in t_grid],
                "t_nll": t_nll,
                "perm_rows": perm_rows,
                "patient_idx": patient_idx,
                "patient_true": int(y_te[patient_idx]),
                "patient_prob": round(fx, 4),
                "shap_base": round(base_val, 4),
                "shap_rows": shap_rows,
            }
        except Exception as e:
            tests.append(
                {
                    "id": "shapley_efficiency",
                    "name": "Shapley 个案归因效率公理 (E[f] + Σφ = f(x)) 精确校验",
                    "passed": False,
                    "message": str(e),
                }
            )
    else:
        tests.append(
            {
                "id": "shapley_efficiency",
                "name": "Shapley 个案归因效率公理 (E[f] + Σφ = f(x)) 精确校验",
                "passed": False,
                "message": "Skipped due to earlier test failure.",
            }
        )

    return {"tests": tests, "metrics": metrics, "trace": trace}
