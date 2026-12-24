"""
Unit 04: Generative Classifiers — Gaussian Naive Bayes & Fisher's LDA
Primary Sources:
  - R. A. Fisher (1936), Annals of Eugenics 7(2):179-188
  - Stanford CS229 Lecture Notes, Part II Sections 4-5
  - ISLP (James et al., 2023), Chapter 4.4
  - Bishop PRML (2006), Chapter 4.2
  - UCI Wine Cultivar Dataset (ID 109)

Implement log_softmax, GaussianNaiveBayes, and LinearDiscriminantAnalysis using NumPy only.
"""
from __future__ import annotations

from typing import Optional
import numpy as np


def log_softmax(scores: np.ndarray) -> np.ndarray:
    """
    Row-wise numerically stable log-softmax:
        log_softmax(s)_k = s_k - log(sum_c exp(s_c))
    Args:
        scores: shape (n, K)
    """
    # TODO: subtract row-wise max before exp/log
    raise NotImplementedError("Implement log_softmax")


class GaussianNaiveBayes:
    """Diagonal-covariance Gaussian Naive Bayes classifier in log-probability space."""

    def __init__(self, var_smoothing: float = 1e-6) -> None:
        self.var_smoothing = var_smoothing
        self.classes_: Optional[np.ndarray] = None
        self.log_priors_: Optional[np.ndarray] = None
        self.means_: Optional[np.ndarray] = None  # shape (K, d)
        self.vars_: Optional[np.ndarray] = None   # shape (K, d)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GaussianNaiveBayes":
        # TODO: estimate log priors, per-class means, and per-class variances (+ var_smoothing * max_var)
        raise NotImplementedError("Implement GaussianNaiveBayes.fit")

    def predict_log_proba(self, X: np.ndarray) -> np.ndarray:
        # TODO: compute joint log-likelihood log pi_k + sum_j log N(x_j | mu_{k,j}, var_{k,j})
        # and normalize rows via log_softmax
        raise NotImplementedError("Implement GaussianNaiveBayes.predict_log_proba")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.exp(self.predict_log_proba(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.classes_ is not None
        idx = np.argmax(self.predict_log_proba(X), axis=1)
        return self.classes_[idx]


class LinearDiscriminantAnalysis:
    """
    Multi-class Linear Discriminant Analysis (shared regularized pooled covariance Sigma):
        delta_k(x) = x^T Sigma^{-1} mu_k - 0.5 * mu_k^T Sigma^{-1} mu_k + log pi_k
    """

    def __init__(self, reg: float = 0.02) -> None:
        self.reg = reg
        self.classes_: Optional[np.ndarray] = None
        self.log_priors_: Optional[np.ndarray] = None
        self.means_: Optional[np.ndarray] = None       # shape (K, d)
        self.cov_: Optional[np.ndarray] = None         # shape (d, d)
        self.coef_: Optional[np.ndarray] = None        # shape (K, d): mu_k^T Sigma^{-1}
        self.intercept_: Optional[np.ndarray] = None   # shape (K,)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearDiscriminantAnalysis":
        # TODO: compute pooled within-class covariance S_w / (n - K),
        # apply shrinkage: Sigma = (1 - reg) * S_w + reg * (trace(S_w) / d) * I,
        # solve Sigma @ W^T = means^T, and store coef_ and intercept_
        raise NotImplementedError("Implement LinearDiscriminantAnalysis.fit")

    def predict_log_proba(self, X: np.ndarray) -> np.ndarray:
        # TODO: compute linear discriminant scores X @ coef_.T + intercept_ and apply log_softmax
        raise NotImplementedError("Implement LinearDiscriminantAnalysis.predict_log_proba")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.exp(self.predict_log_proba(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.classes_ is not None
        idx = np.argmax(self.predict_log_proba(X), axis=1)
        return self.classes_[idx]
