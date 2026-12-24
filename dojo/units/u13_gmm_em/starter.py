"""
Unit 13: Gaussian Mixture Models & Expectation-Maximization (EM)
Primary Sources:
  - Dempster, Laird & Rubin (1977), JRSS-B — The EM Algorithm
  - Stanford CS229 Lecture Notes, Part IV Section 12
  - Bishop PRML (2006), Chapter 9.2-9.4
  - Mathematics for Machine Learning (Deisenroth et al., 2020), Chapter 11
  - UCI Wine Cultivar Dataset (ID 109)

Implement log_gaussian_pdf and GaussianMixture (full-covariance EM + BIC) using NumPy only.
"""
from __future__ import annotations

from typing import List, Optional, Tuple
import numpy as np


def log_gaussian_pdf(X: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """
    Numerically stable multivariate Gaussian log-density for all rows of X:
        log N(x | mu, Sigma) = -0.5 * (d * log(2*pi) + log|Sigma| + (x-mu)^T Sigma^{-1} (x-mu))
    Use np.linalg.slogdet(cov) and np.linalg.solve(cov, diff.T) to avoid overflow/underflow.

    Returns:
        1D array of shape (n,)
    """
    # TODO: compute exact log multivariate Gaussian density
    raise NotImplementedError("Implement log_gaussian_pdf")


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
        self.weights_: Optional[np.ndarray] = None  # (K,)
        self.means_: Optional[np.ndarray] = None    # (K, d)
        self.covs_: Optional[np.ndarray] = None     # (K, d, d)
        self.log_likelihood_history_: List[float] = []

    def _e_step(self, X: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Compute posterior responsibilities gamma_{ik} = P(z_i = k | x_i) using log-sum-exp,
        and return (responsibilities: (n, K), total_log_likelihood: float).
        """
        # TODO: compute log(pi_k) + log N(x_i | mu_k, cov_k), apply log-sum-exp, return (resp, total_ll)
        raise NotImplementedError("Implement GaussianMixture._e_step")

    def _m_step(self, X: np.ndarray, resp: np.ndarray) -> None:
        """Update weights_, means_, and regularized covs_ from responsibilities."""
        # TODO: update pi_k, mu_k, Sigma_k + reg_covar * I
        raise NotImplementedError("Implement GaussianMixture._m_step")

    def fit(self, X: np.ndarray) -> "GaussianMixture":
        # TODO: initialize weights uniform, means via deterministic seeded selection (e.g. k-means++ style),
        # covs as empirical covariance + reg_covar * I; run E-step & M-step until |ll_t - ll_{t-1}| < tol
        raise NotImplementedError("Implement GaussianMixture.fit")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        resp, _ = self._e_step(np.asarray(X, dtype=np.float64))
        return resp

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1).astype(np.int64)

    def bic(self, X: np.ndarray) -> float:
        """
        Bayesian Information Criterion: BIC = -2 * log_likelihood + p * log(n),
        where p = (K - 1) + K * d + K * d * (d + 1) / 2.
        """
        # TODO: compute BIC using _e_step total log-likelihood and free parameter count p
        raise NotImplementedError("Implement GaussianMixture.bic")
