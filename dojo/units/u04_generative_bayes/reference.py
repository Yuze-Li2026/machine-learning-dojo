"""
Unit 04 Reference Implementation: Gaussian Naive Bayes & Shrinkage LDA
"""
from __future__ import annotations

from typing import Optional
import numpy as np


def log_softmax(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float64)
    shifted = scores - np.max(scores, axis=1, keepdims=True)
    lse = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    return shifted - lse


class GaussianNaiveBayes:
    """Diagonal-covariance Gaussian Naive Bayes classifier in log-probability space."""

    def __init__(self, var_smoothing: float = 1e-6) -> None:
        self.var_smoothing = var_smoothing
        self.classes_: Optional[np.ndarray] = None
        self.log_priors_: Optional[np.ndarray] = None
        self.means_: Optional[np.ndarray] = None
        self.vars_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GaussianNaiveBayes":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        n, d = X.shape
        self.classes_ = np.unique(y)
        K = len(self.classes_)
        self.means_ = np.zeros((K, d), dtype=np.float64)
        self.vars_ = np.zeros((K, d), dtype=np.float64)
        self.log_priors_ = np.zeros(K, dtype=np.float64)

        eps = float(self.var_smoothing) * float(np.max(np.var(X, axis=0)) + 1e-12)
        for idx, cls in enumerate(self.classes_):
            Xc = X[y == cls]
            self.log_priors_[idx] = np.log(len(Xc) / n)
            self.means_[idx] = np.mean(Xc, axis=0)
            self.vars_[idx] = np.var(Xc, axis=0) + eps
        return self

    def predict_log_proba(self, X: np.ndarray) -> np.ndarray:
        if self.means_ is None or self.vars_ is None or self.log_priors_ is None:
            raise RuntimeError("GaussianNaiveBayes must be fitted first.")
        X = np.asarray(X, dtype=np.float64)
        K = len(self.log_priors_)
        joint = np.empty((X.shape[0], K), dtype=np.float64)
        for k in range(K):
            log_det = -0.5 * np.sum(np.log(2.0 * np.pi * self.vars_[k]))
            quad = -0.5 * np.sum(((X - self.means_[k]) ** 2) / self.vars_[k], axis=1)
            joint[:, k] = self.log_priors_[k] + log_det + quad
        return log_softmax(joint)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.exp(self.predict_log_proba(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.classes_ is not None
        idx = np.argmax(self.predict_log_proba(X), axis=1)
        return self.classes_[idx]


class LinearDiscriminantAnalysis:
    """Multi-class Linear Discriminant Analysis with shrinkage pooled covariance."""

    def __init__(self, reg: float = 0.02) -> None:
        self.reg = reg
        self.classes_: Optional[np.ndarray] = None
        self.log_priors_: Optional[np.ndarray] = None
        self.means_: Optional[np.ndarray] = None
        self.cov_: Optional[np.ndarray] = None
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearDiscriminantAnalysis":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        n, d = X.shape
        self.classes_ = np.unique(y)
        K = len(self.classes_)
        self.means_ = np.zeros((K, d), dtype=np.float64)
        self.log_priors_ = np.zeros(K, dtype=np.float64)

        S_w = np.zeros((d, d), dtype=np.float64)
        for idx, cls in enumerate(self.classes_):
            Xc = X[y == cls]
            self.log_priors_[idx] = np.log(len(Xc) / n)
            mu_k = np.mean(Xc, axis=0)
            self.means_[idx] = mu_k
            diff = Xc - mu_k
            S_w += diff.T @ diff

        S_w /= max(n - K, 1)
        avg_var = float(np.trace(S_w)) / d
        r = float(np.clip(self.reg, 1e-6, 1.0))
        self.cov_ = (1.0 - r) * S_w + r * avg_var * np.eye(d, dtype=np.float64)

        # Solve Sigma @ coef^T = means^T => coef = (Sigma^{-1} means^T)^T
        W_T = np.linalg.solve(self.cov_, self.means_.T)
        self.coef_ = W_T.T
        self.intercept_ = -0.5 * np.sum(self.means_ * self.coef_, axis=1) + self.log_priors_
        return self

    def predict_log_proba(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None or self.intercept_ is None:
            raise RuntimeError("LinearDiscriminantAnalysis must be fitted first.")
        X = np.asarray(X, dtype=np.float64)
        scores = X @ self.coef_.T + self.intercept_
        return log_softmax(scores)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.exp(self.predict_log_proba(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.classes_ is not None
        idx = np.argmax(self.predict_log_proba(X), axis=1)
        return self.classes_[idx]
