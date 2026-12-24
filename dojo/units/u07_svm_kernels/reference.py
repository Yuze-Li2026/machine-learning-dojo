"""
Unit 07 Reference Implementation: Primal Soft-Margin LinearSVM & RKHS KernelSVM
"""
from __future__ import annotations

from typing import List, Tuple
import numpy as np


def _to_pm(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    return np.where(y <= 0, -1.0, 1.0)


def hinge_loss_and_subgrad(
    X: np.ndarray,
    y_pm: np.ndarray,
    w: np.ndarray,
    b: float,
    C: float = 5.0,
) -> Tuple[float, np.ndarray, float]:
    X = np.asarray(X, dtype=np.float64)
    y_pm = np.asarray(y_pm, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    n = X.shape[0]

    scores = X @ w + float(b)
    margins = y_pm * scores
    hinge = np.maximum(0.0, 1.0 - margins)
    loss = 0.5 * float(w @ w) + (float(C) / n) * float(np.sum(hinge))

    active = (margins < 1.0).astype(np.float64)
    coeff = active * y_pm
    grad_w = w - (float(C) / n) * (X.T @ coeff)
    grad_b = -(float(C) / n) * float(np.sum(coeff))
    return loss, grad_w, grad_b


class LinearSVM:
    def __init__(self, C: float = 5.0, lr: float = 0.05, epochs: int = 800) -> None:
        self.C = C
        self.lr = lr
        self.epochs = epochs
        self.w_: np.ndarray | None = None
        self.b_: float = 0.0
        self.loss_history_: List[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearSVM":
        X = np.asarray(X, dtype=np.float64)
        y_pm = _to_pm(y)
        self.w_ = np.zeros(X.shape[1], dtype=np.float64)
        self.b_ = 0.0
        self.loss_history_ = []

        for t in range(1, self.epochs + 1):
            loss, gw, gb = hinge_loss_and_subgrad(X, y_pm, self.w_, self.b_, self.C)
            self.loss_history_.append(loss)
            step = self.lr / (1.0 + 0.005 * t)
            self.w_ -= step * gw
            self.b_ -= step * gb

        final_loss, _, _ = hinge_loss_and_subgrad(X, y_pm, self.w_, self.b_, self.C)
        self.loss_history_.append(final_loss)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        if self.w_ is None:
            raise RuntimeError("LinearSVM must be fitted first.")
        X = np.asarray(X, dtype=np.float64)
        return X @ self.w_ + self.b_

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.decision_function(X) >= 0.0).astype(np.int64)


def rbf_kernel(X1: np.ndarray, X2: np.ndarray, gamma: float = 0.1) -> np.ndarray:
    X1 = np.asarray(X1, dtype=np.float64)
    X2 = np.asarray(X2, dtype=np.float64)
    sq1 = np.sum(X1 ** 2, axis=1, keepdims=True)
    sq2 = np.sum(X2 ** 2, axis=1, keepdims=True).T
    sq_dists = np.maximum(0.0, sq1 + sq2 - 2.0 * (X1 @ X2.T))
    return np.exp(-float(gamma) * sq_dists)


class KernelSVM:
    """RKHS Representer-Theorem Soft-Margin Kernel SVM."""

    def __init__(self, C: float = 5.0, gamma: float = 0.04, lr: float = 0.05, epochs: int = 500) -> None:
        self.C = C
        self.gamma = gamma
        self.lr = lr
        self.epochs = epochs
        self.X_train_: np.ndarray | None = None
        self.alpha_: np.ndarray | None = None
        self.b_: float = 0.0
        self.loss_history_: List[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KernelSVM":
        X = np.asarray(X, dtype=np.float64)
        y_pm = _to_pm(y)
        n = X.shape[0]
        self.X_train_ = X.copy()
        K = rbf_kernel(X, X, self.gamma)
        self.alpha_ = np.zeros(n, dtype=np.float64)
        self.b_ = 0.0
        self.loss_history_ = []

        for t in range(1, self.epochs + 1):
            Ka = K @ self.alpha_
            scores = Ka + self.b_
            margins = y_pm * scores
            hinge = np.maximum(0.0, 1.0 - margins)
            loss = (0.5 / (n * self.C)) * float(self.alpha_ @ Ka) + float(np.mean(hinge))
            self.loss_history_.append(loss)

            active = (margins < 1.0).astype(np.float64)
            coeff = active * y_pm
            # Exact RKHS natural subgradient (K^{-1}-preconditioned): stationary when alpha = C * coeff
            grad_alpha = (1.0 / self.C) * self.alpha_ - coeff
            grad_b = -float(np.mean(coeff))
            step = self.lr / (1.0 + 0.005 * t)
            self.alpha_ -= step * grad_alpha
            self.b_ -= step * grad_b

        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        if self.X_train_ is None or self.alpha_ is None:
            raise RuntimeError("KernelSVM must be fitted first.")
        X = np.asarray(X, dtype=np.float64)
        K_test = rbf_kernel(X, self.X_train_, self.gamma)
        return K_test @ self.alpha_ + self.b_

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.decision_function(X) >= 0.0).astype(np.int64)
