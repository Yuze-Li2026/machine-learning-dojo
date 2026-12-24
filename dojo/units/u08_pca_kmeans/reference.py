"""
Unit 08 Reference Implementation: SVD PCA & K-Means++ Clustering
"""
from __future__ import annotations

from typing import List, Optional
import numpy as np


class PCA:
    """Principal Component Analysis via Singular Value Decomposition of centered X."""

    def __init__(self, n_components: int = 10) -> None:
        self.n_components = n_components
        self.mean_: Optional[np.ndarray] = None
        self.components_: Optional[np.ndarray] = None
        self.explained_variance_: Optional[np.ndarray] = None
        self.explained_variance_ratio_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "PCA":
        X = np.asarray(X, dtype=np.float64)
        n = X.shape[0]
        self.mean_ = np.mean(X, axis=0)
        Xc = X - self.mean_
        _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
        all_var = (s ** 2) / max(n - 1, 1)
        total_var = float(np.sum(all_var))
        k = min(self.n_components, Vt.shape[0])
        self.components_ = Vt[:k]
        self.explained_variance_ = all_var[:k]
        self.explained_variance_ratio_ = all_var[:k] / total_var if total_var > 0 else np.zeros(k)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.components_ is None:
            raise RuntimeError("PCA must be fitted before transform().")
        X = np.asarray(X, dtype=np.float64)
        return (X - self.mean_) @ self.components_.T

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.components_ is None:
            raise RuntimeError("PCA must be fitted before inverse_transform().")
        Z = np.asarray(Z, dtype=np.float64)
        return Z @ self.components_ + self.mean_


class KMeans:
    """Lloyd's K-Means with K-Means++ distance-squared seeding."""

    def __init__(self, n_clusters: int = 8, max_iter: int = 60, tol: float = 1e-4, seed: int = 42) -> None:
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.seed = seed
        self.centroids_: Optional[np.ndarray] = None
        self.labels_: Optional[np.ndarray] = None
        self.inertia_history_: List[float] = []
        self.centroid_history_: List[np.ndarray] = []

    def _init_kmeans_pp(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n, d = X.shape
        centroids = np.empty((self.n_clusters, d), dtype=np.float64)
        first_idx = int(rng.integers(0, n))
        centroids[0] = X[first_idx]
        min_sq_dists = np.sum((X - centroids[0]) ** 2, axis=1)

        for k in range(1, self.n_clusters):
            total = float(np.sum(min_sq_dists))
            if total <= 1e-12:
                next_idx = int(rng.integers(0, n))
            else:
                probs = min_sq_dists / total
                next_idx = int(rng.choice(n, p=probs))
            centroids[k] = X[next_idx]
            new_sq = np.sum((X - centroids[k]) ** 2, axis=1)
            min_sq_dists = np.minimum(min_sq_dists, new_sq)
        return centroids

    def fit(self, X: np.ndarray) -> "KMeans":
        X = np.asarray(X, dtype=np.float64)
        rng = np.random.default_rng(self.seed)
        centroids = self._init_kmeans_pp(X, rng)
        self.inertia_history_ = []
        self.centroid_history_ = [centroids.copy()]

        labels = np.zeros(X.shape[0], dtype=np.int64)
        for _ in range(self.max_iter):
            sq_dists = np.sum((X[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
            labels = np.argmin(sq_dists, axis=1)
            inertia = float(np.sum(sq_dists[np.arange(X.shape[0]), labels]))
            self.inertia_history_.append(inertia)

            new_centroids = centroids.copy()
            for k in range(self.n_clusters):
                mask = labels == k
                if np.any(mask):
                    new_centroids[k] = np.mean(X[mask], axis=0)
                else:
                    new_centroids[k] = X[int(rng.integers(0, X.shape[0]))]

            shift = float(np.linalg.norm(new_centroids - centroids))
            centroids = new_centroids
            self.centroid_history_.append(centroids.copy())
            if shift < self.tol:
                break

        self.centroids_ = centroids
        self.labels_ = labels
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.centroids_ is None:
            raise RuntimeError("KMeans must be fitted before predict().")
        X = np.asarray(X, dtype=np.float64)
        sq_dists = np.sum((X[:, None, :] - self.centroids_[None, :, :]) ** 2, axis=2)
        return np.argmin(sq_dists, axis=1).astype(np.int64)
