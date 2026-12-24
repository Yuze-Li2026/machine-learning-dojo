"""
Unit 08: PCA Spectral Decomposition & K-Means++ Clustering
Primary Sources:
  - Karl Pearson (1901), Philosophical Magazine
  - Stuart P. Lloyd (1982), IEEE Trans. Information Theory
  - Mathematics for Machine Learning (Deisenroth et al., 2020), Chapter 10
  - UCI Optical Recognition of Handwritten Digits (ID 80, Alpaydin & Kaynak 1998)

Implement PCA and KMeans (with K-Means++ initialization) using NumPy only.
"""
from __future__ import annotations

from typing import List, Optional
import numpy as np


class PCA:
    """Principal Component Analysis via Singular Value Decomposition of centered X."""

    def __init__(self, n_components: int = 10) -> None:
        self.n_components = n_components
        self.mean_: Optional[np.ndarray] = None
        self.components_: Optional[np.ndarray] = None  # shape (k, d)
        self.explained_variance_: Optional[np.ndarray] = None
        self.explained_variance_ratio_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "PCA":
        # TODO: center X, run np.linalg.svd(Xc, full_matrices=False),
        # store top-k right singular vectors Vt[:k], explained variance & ratios
        raise NotImplementedError("Implement PCA.fit")

    def transform(self, X: np.ndarray) -> np.ndarray:
        # TODO: project (X - self.mean_) @ self.components_.T
        raise NotImplementedError("Implement PCA.transform")

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        # TODO: reconstruct Z @ self.components_ + self.mean_
        raise NotImplementedError("Implement PCA.inverse_transform")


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
        # TODO: pick first centroid uniformly; pick remaining with probability proportional to min squared distance
        raise NotImplementedError("Implement KMeans._init_kmeans_pp")

    def fit(self, X: np.ndarray) -> "KMeans":
        # TODO: alternate assignment & centroid update; record inertia_history_ and centroid_history_
        raise NotImplementedError("Implement KMeans.fit")

    def predict(self, X: np.ndarray) -> np.ndarray:
        # TODO: assign each row of X to nearest centroid
        raise NotImplementedError("Implement KMeans.predict")
