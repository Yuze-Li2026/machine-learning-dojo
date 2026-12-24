"""
Unit 08 Evaluator & Real Eigen-Digits / K-Means Trajectory Trace Extractor.
Runs on UCI Optical Recognition of Handwritten Digits (ID 80, Alpaydin & Kaynak 1998).
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List
import numpy as np


def _cluster_purity(y_true: np.ndarray, cluster_labels: np.ndarray) -> float:
    total = len(y_true)
    correct = 0
    for c in np.unique(cluster_labels):
        mask = cluster_labels == c
        _, counts = np.unique(y_true[mask], return_counts=True)
        correct += int(np.max(counts))
    return correct / max(total, 1)


def evaluate(user_mod: Any, load_dataset: Callable[[str], Any], params: Dict[str, Any]) -> Dict[str, Any]:
    ds = load_dataset("uci_digits")
    X, y = ds.X, ds.y

    n_components = int(params.get("n_components", 12))
    n_clusters = int(params.get("n_clusters", 8))

    tests: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {}
    trace: Dict[str, Any] | None = None

    # Test 1: PCA Orthogonality, Variance Spectrum & Eckart-Young Reconstruction
    pca_ok = False
    pca_full = None
    pca_live = None
    try:
        pca_full = user_mod.PCA(n_components=32).fit(X)
        V = pca_full.components_
        assert V.shape == (32, 64), f"Expected components shape (32, 64), got {V.shape}"
        ortho_err = float(np.max(np.abs(V @ V.T - np.eye(32))))
        assert ortho_err < 1e-10, f"Components must be orthonormal (max|VV^T - I|={ortho_err:.2e})"

        ratios = pca_full.explained_variance_ratio_
        assert np.all(np.diff(ratios) <= 1e-12), "Explained variance ratios must be monotonically non-increasing"
        cum32 = float(np.sum(ratios))
        assert cum32 > 0.95, f"Expected top-32 PCs on UCI Digits to explain >95% variance, got {cum32:.4f}"

        pca_live = user_mod.PCA(n_components=n_components).fit(X)
        Z = pca_live.transform(X)
        X_rec = pca_live.inverse_transform(Z)
        rec_mse = float(np.mean((X - X_rec) ** 2))

        # Check full-rank zero reconstruction error
        pca_64 = user_mod.PCA(n_components=64).fit(X)
        rec_full_err = float(np.max(np.abs(X - pca_64.inverse_transform(pca_64.transform(X)))))
        assert rec_full_err < 1e-9, f"Full-rank PCA reconstruction error should be ~0, got {rec_full_err:.2e}"

        pca_ok = True
        tests.append(
            {
                "id": "pca_svd",
                "name": "PCA 正交性、方差谱单调性与满秩零重构校验",
                "passed": True,
                "message": f"max|VVᵀ-I|={ortho_err:.1e}, 前32维解释方差={cum32 * 100:.1f}%, k={n_components} 重构 MSE={rec_mse:.2f}.",
            }
        )
    except Exception as e:
        tests.append(
            {
                "id": "pca_svd",
                "name": "PCA 正交性、方差谱单调性与满秩零重构校验",
                "passed": False,
                "message": str(e),
            }
        )

    # Test 2: K-Means++ Inertia Monotonicity & Real Digits Cluster Purity
    km_ok = False
    if pca_ok:
        try:
            km10 = user_mod.KMeans(n_clusters=10, max_iter=60, seed=42).fit(X)
            hist = km10.inertia_history_
            assert len(hist) >= 2, "KMeans should record inertia across iterations"
            diffs = np.diff(hist)
            assert float(np.max(diffs)) <= 1e-5, f"Lloyd inertia must be non-increasing (max increase={np.max(diffs):.2e})"
            purity10 = _cluster_purity(y, km10.labels_)
            assert purity10 >= 0.65, f"Expected unsupervised 10-cluster purity >= 65% on UCI Digits, got {purity10:.3f}"
            km_ok = True
            tests.append(
                {
                    "id": "kmeans_lloyd",
                    "name": "K-Means++ 惯量单调下降与手写数字无监督簇纯度校验",
                    "passed": True,
                    "message": f"惯量 {hist[0]:.0f} → {hist[-1]:.0f} 单调收敛 ({len(hist)} 轮), K=10 无监督纯度={purity10 * 100:.1f}%.",
                }
            )
        except Exception as e:
            tests.append(
                {
                    "id": "kmeans_lloyd",
                    "name": "K-Means++ 惯量单调下降与手写数字无监督簇纯度校验",
                    "passed": False,
                    "message": str(e),
                }
            )
    else:
        tests.append(
            {
                "id": "kmeans_lloyd",
                "name": "K-Means++ 惯量单调下降与手写数字无监督簇纯度校验",
                "passed": False,
                "message": "Skipped because PCA failed.",
            }
        )

    if pca_ok and km_ok and pca_full is not None and pca_live is not None:
        # 2D PCA projection + K-Means++ run in 2D so learners watch real centroids walk in the 2D scatter!
        pca2 = user_mod.PCA(n_components=2).fit(X)
        Z2 = pca2.transform(X)
        km2 = user_mod.KMeans(n_clusters=n_clusters, max_iter=40, seed=42).fit(Z2)
        km_high = user_mod.KMeans(n_clusters=n_clusters, max_iter=50, seed=42).fit(pca_live.transform(X))
        purity_live = _cluster_purity(y, km_high.labels_)

        # Sample 400 real digits cleanly for scatter visualization
        step = max(1, len(X) // 400)
        scatter_pts = [
            {
                "x": round(float(Z2[i, 0]), 2),
                "y": round(float(Z2[i, 1]), 2),
                "digit": int(y[i]),
                "cluster": int(km2.labels_[i]),
            }
            for i in range(0, len(X), step)
        ]

        # Real centroid trajectories across iterations (list of [k][step] -> [x, y])
        centroid_paths = []
        for c_idx in range(n_clusters):
            centroid_paths.append(
                [
                    [round(float(step_c[c_idx, 0]), 2), round(float(step_c[c_idx, 1]), 2)]
                    for step_c in km2.centroid_history_
                ]
            )

        # Top 8 real Eigen-Digits (8x8 matrices)
        eigen_digits = [
            {
                "index": j + 1,
                "var_ratio": round(float(pca_full.explained_variance_ratio_[j]) * 100.0, 2),
                "grid": [[round(float(v), 4) for v in row] for row in pca_full.components_[j].reshape(8, 8)],
            }
            for j in range(8)
        ]

        # Real Original vs Reconstructed digits (one example of digits 0, 2, 3, 8)
        reconstructions = []
        X_rec_live = pca_live.inverse_transform(pca_live.transform(X))
        for target_d in (0, 2, 3, 8):
            idx = int(np.where(y == target_d)[0][0])
            reconstructions.append(
                {
                    "digit": target_d,
                    "original": [[round(float(v), 2) for v in row] for row in X[idx].reshape(8, 8)],
                    "reconstructed": [[round(float(v), 2) for v in row] for row in X_rec_live[idx].reshape(8, 8)],
                    "mse": round(float(np.mean((X[idx] - X_rec_live[idx]) ** 2)), 2),
                }
            )

        cum_var = np.cumsum(pca_full.explained_variance_ratio_)
        k_var = float(np.sum(pca_live.explained_variance_ratio_))
        rec_mse_live = float(np.mean((X - X_rec_live) ** 2))

        metrics = {
            f"前 {n_components} 维累计解释方差": f"{k_var * 100:.1f}%",
            f"k={n_components} 像素重构 RMSE": round(float(np.sqrt(rec_mse_live)), 3),
            f"K={n_clusters} 无监督簇纯度": f"{purity_live * 100:.1f}%",
            "K-Means 收敛轮数": len(km_high.inertia_history_),
        }

        trace = {
            "kind": "pca_kmeans_digits",
            "n_components": n_components,
            "n_clusters": n_clusters,
            "scree_dims": list(range(1, 33)),
            "scree_var": [round(float(v) * 100.0, 2) for v in pca_full.explained_variance_ratio_],
            "scree_cum": [round(float(v) * 100.0, 2) for v in cum_var],
            "eigen_digits": eigen_digits,
            "reconstructions": reconstructions,
            "scatter": scatter_pts,
            "centroid_paths": centroid_paths,
            "inertia_history": [round(float(v), 1) for v in km_high.inertia_history_],
        }

    return {"tests": tests, "metrics": metrics, "trace": trace}
