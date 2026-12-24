"""
Unit 13 Reference Implementation: Full-Covariance Gaussian Mixture Model & EM Algorithm
"""
from __future__ import annotations

from typing import List, Optional, Tuple
import numpy as np


def log_gaussian_pdf(X: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    cov = np.asarray(cov, dtype=np.float64)
    d = X.shape[1]
    sign, logdet = np.linalg.slogdet(cov)
    if sign <= 0:
        raise ValueError("Covariance matrix must be positive definite.")
    diff = X - mean  # (n, d)
    sol = np.linalg.solve(cov, diff.T)  # (d, n)
    maha = np.sum(diff.T * sol, axis=0)  # (n,)
    return -0.5 * (d * np.log(2.0 * np.pi) + logdet + maha)


class GaussianMixture:
    """Full-covariance Gaussian Mixture Model trained via Expectation-Maximization."""

    def __init__(
        self,
        n_components: int = 3,
        max_iter: int = 80,
        tol: float = 1e-5,
        reg_covar: float = 0.05,
        seed: int = 42,
    ) -> None:
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.reg_covar = reg_covar
        self.seed = seed
        self.weights_: Optional[np.ndarray] = None
        self.means_: Optional[np.ndarray] = None
        self.covs_: Optional[np.ndarray] = None
        self.log_likelihood_history_: List[float] = []

    def _e_step(self, X: np.ndarray) -> Tuple[np.ndarray, float]:
        assert self.weights_ is not None and self.means_ is not None and self.covs_ is not None
        n = X.shape[0]
        K = self.n_components
        log_joint = np.empty((n, K), dtype=np.float64)
        for k in range(K):
            log_w = np.log(max(float(self.weights_[k]), 1e-12))
            log_joint[:, k] = log_w + log_gaussian_pdf(X, self.means_[k], self.covs_[k])

        max_lj = np.max(log_joint, axis=1, keepdims=True)
        log_norm = max_lj + np.log(np.sum(np.exp(log_joint - max_lj), axis=1, keepdims=True))
        log_resp = log_joint - log_norm
        resp = np.exp(log_resp)
        total_ll = float(np.sum(log_norm))
        return resp, total_ll

    def _m_step(self, X: np.ndarray, resp: np.ndarray) -> None:
        n, d = X.shape
        K = self.n_components
        nk = np.sum(resp, axis=0) + 1e-10
        self.weights_ = nk / float(np.sum(nk))
        self.means_ = (resp.T @ X) / nk[:, None]

        covs = np.empty((K, d, d), dtype=np.float64)
        eye = np.eye(d, dtype=np.float64) * float(self.reg_covar)
        for k in range(K):
            diff = X - self.means_[k]
            weighted = diff * resp[:, k : k + 1]
            covs[k] = (weighted.T @ diff) / nk[k] + eye
        self.covs_ = covs

    def _init_params(self, X: np.ndarray) -> None:
        n, d = X.shape
        K = self.n_components
        rng = np.random.default_rng(self.seed)

        # K-Means++ seeding for stable EM convergence
        means = np.empty((K, d), dtype=np.float64)
        means[0] = X[int(rng.integers(0, n))]
        min_sq = np.sum((X - means[0]) ** 2, axis=1)
        for k in range(1, K):
            tot = float(np.sum(min_sq))
            idx = int(rng.choice(n, p=min_sq / tot)) if tot > 1e-12 else int(rng.integers(0, n))
            means[k] = X[idx]
            min_sq = np.minimum(min_sq, np.sum((X - means[k]) ** 2, axis=1))

        base_cov = np.cov(X, rowvar=False) + np.eye(d, dtype=np.float64) * float(self.reg_covar)
        if base_cov.ndim == 0:
            base_cov = np.array([[float(base_cov)]])
        self.weights_ = np.full(K, 1.0 / K, dtype=np.float64)
        self.means_ = means
        self.covs_ = np.array([base_cov.copy() for _ in range(K)], dtype=np.float64)

    def fit(self, X: np.ndarray) -> "GaussianMixture":
        X = np.asarray(X, dtype=np.float64)
        self._init_params(X)
        self.log_likelihood_history_ = []

        prev_ll: Optional[float] = None
        for _ in range(self.max_iter):
            resp, ll = self._e_step(X)
            self.log_likelihood_history_.append(ll)
            self._m_step(X, resp)
            if prev_ll is not None and abs(ll - prev_ll) < self.tol:
                break
            prev_ll = ll

        _, final_ll = self._e_step(X)
        self.log_likelihood_history_.append(final_ll)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        resp, _ = self._e_step(np.asarray(X, dtype=np.float64))
        return resp

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1).astype(np.int64)

    def bic(self, X: np.ndarray) -> float:
        X = np.asarray(X, dtype=np.float64)
        n, d = X.shape
        K = self.n_components
        _, ll = self._e_step(X)
        n_params = (K - 1) + K * d + K * d * (d + 1) // 2
        return float(-2.0 * ll + n_params * np.log(n))
