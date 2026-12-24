"""
Unit 01 Reference Implementation: Linear Regression, Feature Conditioning & Gradient Descent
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
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        self.std_ = np.where(std == 0.0, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("StandardScaler must be fitted before transform().")
        X = np.asarray(X, dtype=np.float64)
        return (X - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def mse_loss_and_grad(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    b: float,
) -> Tuple[float, np.ndarray, float]:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    n = X.shape[0]
    residual = X @ w + float(b) - y
    loss = float(0.5 * np.mean(residual ** 2))
    grad_w = (X.T @ residual) / n
    grad_b = float(np.mean(residual))
    return loss, grad_w, grad_b


def fit_normal_equation(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, float]:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ones = np.ones((X.shape[0], 1), dtype=np.float64)
    X_aug = np.hstack([X, ones])
    theta, *_ = np.linalg.lstsq(X_aug, y, rcond=None)
    return theta[:-1], float(theta[-1])


def fit_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    lr: float = 0.1,
    epochs: int = 200,
) -> Dict[str, object]:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    w = np.zeros(X.shape[1], dtype=np.float64)
    b = 0.0
    loss_history: List[float] = []
    w_history: List[np.ndarray] = []

    for _ in range(epochs):
        loss, grad_w, grad_b = mse_loss_and_grad(X, y, w, b)
        loss_history.append(loss)
        w_history.append(w.copy())
        w = w - lr * grad_w
        b = b - lr * grad_b

    final_loss, _, _ = mse_loss_and_grad(X, y, w, b)
    loss_history.append(final_loss)
    w_history.append(w.copy())

    return {
        "w": w,
        "b": float(b),
        "loss_history": loss_history,
        "w_history": w_history,
    }
