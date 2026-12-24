"""
Unit 01: Linear Regression, Feature Conditioning & Gradient Descent
Primary Sources:
  - Stanford CS229 Lecture Notes, Section 1.1-1.2
  - ISLP (James et al., 2023), Chapter 3
  - Efron et al. (2004), Annals of Statistics (Diabetes Dataset)

Implement the core modules below using NumPy only.
"""
from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np


class StandardScaler:
    """Zero-mean, unit-variance feature standardization fitted ONLY on training data."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "StandardScaler":
        # TODO: compute per-feature mean and std (guard against zero std with 1.0)
        raise NotImplementedError("Implement StandardScaler.fit")

    def transform(self, X: np.ndarray) -> np.ndarray:
        # TODO: return (X - self.mean_) / self.std_
        raise NotImplementedError("Implement StandardScaler.transform")

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def mse_loss_and_grad(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    b: float,
) -> Tuple[float, np.ndarray, float]:
    """
    Compute J(w, b) = (1 / (2n)) * ||X @ w + b - y||_2^2 and analytical gradients.

    Returns:
        loss: scalar float
        grad_w: shape (d,)
        grad_b: scalar float
    """
    # TODO: compute residual = X @ w + b - y, loss, grad_w, grad_b
    raise NotImplementedError("Implement mse_loss_and_grad")


def fit_normal_equation(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Closed-form OLS solution: theta* = (X_tilde^T X_tilde)^{-1} X_tilde^T y.
    Use `np.linalg.pinv` or `np.linalg.lstsq` for numerical stability.

    Returns:
        (w, b) where w has shape (d,) and b is float
    """
    # TODO: augment X with a column of ones and solve for [w, b]
    raise NotImplementedError("Implement fit_normal_equation")


def fit_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    lr: float = 0.1,
    epochs: int = 200,
) -> Dict[str, object]:
    """
    Batch Gradient Descent starting from w = zeros(d), b = 0.0.

    Returns a dictionary containing:
        - "w": final weight vector of shape (d,)
        - "b": final bias float
        - "loss_history": list of loss values at each iteration (including initial loss)
        - "w_history": list of w.copy() vectors at each iteration (including initial w)
    """
    # TODO: run batch GD using mse_loss_and_grad and record loss_history & w_history
    raise NotImplementedError("Implement fit_gradient_descent")
