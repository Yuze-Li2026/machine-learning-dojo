"""
Unit 07: Support Vector Machines & The Kernel Trick
Primary Sources:
  - Cortes & Vapnik (1995), Support-Vector Networks, Machine Learning 20(3)
  - Stanford CS229 Lecture Notes, Section 6
  - Bishop PRML (2006), Chapter 7.1
  - UCI Breast Cancer Wisconsin (Diagnostic), ID 17

Implement LinearSVM, rbf_kernel, and KernelSVM using NumPy only.
"""
from __future__ import annotations

from typing import List, Tuple
import numpy as np


def hinge_loss_and_subgrad(
    X: np.ndarray,
    y_pm: np.ndarray,
    w: np.ndarray,
    b: float,
    C: float = 5.0,
) -> Tuple[float, np.ndarray, float]:
    """
    Primal soft-margin SVM objective for labels y_pm in {-1, +1}:
        J(w, b) = 0.5 * ||w||_2^2 + (C / n) * sum_i max(0, 1 - y_i * (x_i^T w + b))

    Returns:
        (loss, subgrad_w, subgrad_b)
    """
    # TODO: compute margins = y_pm * (X @ w + b), active mask (margins < 1), loss & subgradients
    raise NotImplementedError("Implement hinge_loss_and_subgrad")


class LinearSVM:
    def __init__(self, C: float = 5.0, lr: float = 0.05, epochs: int = 800) -> None:
        self.C = C
        self.lr = lr
        self.epochs = epochs
        self.w_: np.ndarray | None = None
        self.b_: float = 0.0
        self.loss_history_: List[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearSVM":
        """Accept binary labels in {0, 1} or {-1, +1}, convert internally to {-1, +1}."""
        # TODO: optimize primal objective using hinge_loss_and_subgrad (decaying lr recommended)
        raise NotImplementedError("Implement LinearSVM.fit")

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        # TODO: return X @ w_ + b_
        raise NotImplementedError("Implement LinearSVM.decision_function")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return binary predictions in {0, 1}."""
        return (self.decision_function(X) >= 0.0).astype(np.int64)


def rbf_kernel(X1: np.ndarray, X2: np.ndarray, gamma: float = 0.1) -> np.ndarray:
    """
    Vectorized Gaussian RBF kernel matrix K_{ij} = exp(-gamma * ||X1_i - X2_j||_2^2).
    Shape: (len(X1), len(X2)).
    """
    # TODO: compute squared Euclidean distance matrix vectorized and apply exp(-gamma * sq_dists)
    raise NotImplementedError("Implement rbf_kernel")


class KernelSVM:
    """
    RKHS Representer-Theorem Soft-Margin Kernel SVM:
        f(x) = sum_j alpha_j * K(x, x_j) + b
        min_{alpha, b}  0.5 * alpha^T K alpha + C * sum_i max(0, 1 - y_i * f(x_i))
    """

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
        # TODO: compute K = rbf_kernel(X, X, self.gamma) and optimize alpha, b via RKHS natural subgradient:
        #   grad_alpha = (1 / C) * alpha - (active * y_pm)
        #   grad_b     = -mean(active * y_pm)
        raise NotImplementedError("Implement KernelSVM.fit")

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        # TODO: compute rbf_kernel(X, self.X_train_, self.gamma) @ self.alpha_ + self.b_
        raise NotImplementedError("Implement KernelSVM.decision_function")

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.decision_function(X) >= 0.0).astype(np.int64)
