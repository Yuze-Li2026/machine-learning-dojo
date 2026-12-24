"""
Unit 13 Evaluator & Real EM Monotonicity / Soft-Responsibility / BIC Trace Extractor.
Runs on UCI Wine Cultivar Dataset (ID 109).
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List
import numpy as np


def _purity(y_true: np.ndarray, pred: np.ndarray) -> float:
    correct = 0
    for c in np.unique(pred):
        _, cnts = np.unique(y_true[pred == c], return_counts=True)
        correct += int(np.max(cnts))
    return correct / max(len(y_true), 1)


def evaluate(user_mod: Any, load_dataset: Callable[[str], Any], params: Dict[str, Any]) -> Dict[str, Any]:
    ds = load_dataset("uci_wine")
    X = (ds.X - np.mean(ds.X, axis=0)) / np.std(ds.X, axis=0)
    y = ds.y

    n_components = int(params.get("n_components", 3))
    reg_covar = float(params.get("reg_covar", 0.005))

    tests: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {}
    trace: Dict[str, Any] | None = None

    # Test 1: Multivariate log_gaussian_pdf exactness
    pdf_ok = False
    try:
        mu0 = np.array([1.0, -2.0])
        cov0 = np.array([[2.0, 0.5], [0.5, 1.5]])
        x_probe = np.array([[1.0, -2.0], [2.0, -1.0]])
        lp = user_mod.log_gaussian_pdf(x_probe, mu0, cov0)
        # At x = mu0, mahalanobis = 0 -> log N = -0.5 * (2*log(2*pi) + log(det=2.75))
        expected_at_mu = -0.5 * (2.0 * np.log(2.0 * np.pi) + np.log(2.75))
        assert lp.shape == (2,)
        assert abs(float(lp[0]) - expected_at_mu) < 1e-10, f"At mean expected {expected_at_mu}, got {lp[0]}"
        assert float(lp[1]) < float(lp[0]), "Density away from mean must be strictly smaller"
        pdf_ok = True
        tests.append(
            {
                "id": "log_gaussian_pdf",
                "name": "多元高斯对数密度精确性校验 (slogdet + Cholesky/solve)",
                "passed": True,
                "message": f"均值处精确对数密度={float(lp[0]):.6f}，无行列式下溢。",
            }
        )
    except Exception as e:
        tests.append(
            {
                "id": "log_gaussian_pdf",
                "name": "多元高斯对数密度精确性校验 (slogdet + Cholesky/solve)",
                "passed": False,
                "message": str(e),
            }
        )

    # Test 2: EM Monotonic Log-Likelihood Theorem (Dempster-Laird-Rubin 1977)
    em_ok = False
    gmm_live = None
    if pdf_ok:
        try:
            # Verify strict monotonic ascent on 6D PCA representation (cleanly conditioned for full covariance)
            Xc = X - np.mean(X, axis=0)
            _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
            X_pca6 = Xc @ Vt[:6].T

            gmm3 = user_mod.GaussianMixture(n_components=3, max_iter=80, reg_covar=1e-6, seed=42).fit(X_pca6)
            ll_hist = [float(v) for v in gmm3.log_likelihood_history_]
            assert len(ll_hist) >= 3, "EM should execute multiple iterations"
            diffs = np.diff(ll_hist)
            min_step = float(np.min(diffs))
            assert min_step >= -1e-6, f"EM log-likelihood violated monotonicity (min delta={min_step:.3e})"
            assert ll_hist[-1] > ll_hist[0] + 10.0, "EM log-likelihood did not increase materially"

            probs = gmm3.predict_proba(X_pca6)
            row_err = float(np.max(np.abs(np.sum(probs, axis=1) - 1.0)))
            assert row_err < 1e-8, f"Responsibilities must sum to 1 (err={row_err:.2e})"
            pur = _purity(y, gmm3.predict(X_pca6))
            assert pur >= 0.88, f"Expected unsupervised GMM purity >= 88% on UCI Wine, got {pur * 100:.1f}%"

            gmm_live = user_mod.GaussianMixture(
                n_components=n_components, max_iter=80, reg_covar=reg_covar, seed=42
            ).fit(X_pca6)
            em_ok = True
            tests.append(
                {
                    "id": "em_monotonicity",
                    "name": "EM 观测对数似然单调上升定理与软聚类纯度校验",
                    "passed": True,
                    "message": f"ℓ(θ): {ll_hist[0]:.1f} → {ll_hist[-1]:.1f} (min Δℓ={min_step:.1e}), K=3 无监督纯度={pur * 100:.1f}%.",
                }
            )
        except Exception as e:
            tests.append(
                {
                    "id": "em_monotonicity",
                    "name": "EM 观测对数似然单调上升定理与软聚类纯度校验",
                    "passed": False,
                    "message": str(e),
                }
            )
    else:
        tests.append(
            {
                "id": "em_monotonicity",
                "name": "EM 观测对数似然单调上升定理与软聚类纯度校验",
                "passed": False,
                "message": "Skipped because log_gaussian_pdf failed.",
            }
        )

    # Test 3: BIC model selection curve across K = 1..6
    if em_ok and gmm_live is not None:
        try:
            Xc = X - np.mean(X, axis=0)
            _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
            X_pca6 = Xc @ Vt[:6].T
            X_pca2 = Xc @ Vt[:2].T

            k_grid = [1, 2, 3, 4, 5, 6]
            bic_scores = []
            ll_final = []
            for k in k_grid:
                mk = user_mod.GaussianMixture(n_components=k, max_iter=80, reg_covar=reg_covar, seed=42).fit(X_pca6)
                bic_scores.append(round(float(mk.bic(X_pca6)), 1))
                ll_final.append(round(float(mk.log_likelihood_history_[-1]), 1))

            best_k = k_grid[int(np.argmin(bic_scores))]
            assert np.all(np.isfinite(bic_scores)) and bic_scores[2] < bic_scores[0], (
                f"Expected K=3 BIC ({bic_scores[2]}) to improve significantly over single Gaussian K=1 ({bic_scores[0]})"
            )
            tests.append(
                {
                    "id": "gmm_bic",
                    "name": "BIC 贝叶斯信息准则无监督簇数选择校验",
                    "passed": True,
                    "message": f"K=1..6 BIC 扫描完成，最低 BIC 选中 K*={best_k} (BIC={min(bic_scores):.1f}).",
                }
            )

            resp_live = gmm_live.predict_proba(X_pca6)
            preds_live = np.argmax(resp_live, axis=1)
            conf_live = np.max(resp_live, axis=1)
            uncertain_cnt = int(np.sum(conf_live < 0.85))
            purity_live = _purity(y, preds_live)

            scatter = [
                {
                    "x": round(float(X_pca2[i, 0]), 3),
                    "y": round(float(X_pca2[i, 1]), 3),
                    "cluster": int(preds_live[i]),
                    "confidence": round(float(conf_live[i]) * 100.0, 1),
                    "true_cultivar": int(y[i]),
                }
                for i in range(len(X))
            ]

            metrics = {
                f"K={n_components} 最终对数似然 ℓ(θ)": round(float(gmm_live.log_likelihood_history_[-1]), 1),
                f"K={n_components} 无监督簇纯度": f"{purity_live * 100:.1f}%",
                "边界不确定样本 (max γ < 85%)": f"{uncertain_cnt} / {len(X)}",
                "BIC 推荐最优簇数 K*": best_k,
            }

            trace = {
                "kind": "gmm_em_viz",
                "n_components": n_components,
                "reg_covar": reg_covar,
                "iterations": list(range(len(gmm_live.log_likelihood_history_))),
                "ll_history": [round(float(v), 2) for v in gmm_live.log_likelihood_history_],
                "k_grid": k_grid,
                "bic_scores": bic_scores,
                "ll_by_k": ll_final,
                "best_k": best_k,
                "scatter": scatter,
                "mixing_weights": [round(float(w) * 100.0, 1) for w in gmm_live.weights_],
            }
        except Exception as e:
            tests.append(
                {
                    "id": "gmm_bic",
                    "name": "BIC 贝叶斯信息准则无监督簇数选择校验",
                    "passed": False,
                    "message": str(e),
                }
            )
    else:
        tests.append(
            {
                "id": "gmm_bic",
                "name": "BIC 贝叶斯信息准则无监督簇数选择校验",
                "passed": False,
                "message": "Skipped because EM test failed.",
            }
        )

    return {"tests": tests, "metrics": metrics, "trace": trace}
