"""
Unit 03: Logistic Regression, Maximum Likelihood & ROC Analysis
Primary Sources:
  - D. R. Cox (1958), JRSS-B
  - Stanford CS229 Lecture Notes, Section 2.1
  - ISLP (James et al., 2023), Chapter 4.3
  - UCI Breast Cancer Wisconsin (Diagnostic), ID 17

Implement the core modules below using NumPy only.
"""
from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Numerically stable sigmoid sigma(z) = 1 / (1 + exp(-z)).
    Must handle extreme values like z = -1000 or z = +1000 without overflow warnings or NaN.
    """
    # TODO: handle positive and negative entries stably using np.where
    raise NotImplementedError("Implement numerically stable sigmoid")


def bce_loss_and_grad(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    b: float,
    lam: float = 0.0,
) -> Tuple[float, np.ndarray, float]:
    """
    Compute L2-regularized binary cross-entropy loss and gradients:
        L = -(1/n) * sum(y * log(p) + (1-y) * log(1-p)) + (lam / 2) * ||w||_2^2
    Hint: log(1 + exp(z)) - y * z (using np.logaddexp(0, z)) is numerically exact even for large |z|.

    Returns:
        (loss, grad_w, grad_b)
    """
    # TODO: implement stable BCE loss and gradients
    raise NotImplementedError("Implement bce_loss_and_grad")


class LogisticRegression:
    def __init__(self, lr: float = 0.2, epochs: int = 600, lam: float = 0.01) -> None:
        self.lr = lr
        self.epochs = epochs
        self.lam = lam
        self.w_: np.ndarray | None = None
        self.b_: float = 0.0
        self.loss_history_: List[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegression":
        # TODO: initialize w_=zeros(d), b_=0.0 and optimize with bce_loss_and_grad
        raise NotImplementedError("Implement LogisticRegression.fit")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        # TODO: return P(y=1 | x) using sigmoid(X @ w_ + b_)
        raise NotImplementedError("Implement LogisticRegression.predict_proba")

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(np.int64)


def compute_roc_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Compute exact Receiver Operating Characteristic (ROC) curve and area under curve (AUC).

    Returns:
        fpr: 1D array starting at 0.0 and ending at 1.0
        tpr: 1D array starting at 0.0 and ending at 1.0
        thresholds: descending probability thresholds
        auc: float in [0, 1] computed via trapezoidal rule
    """
    # TODO: sort by descending y_prob, accumulate TP/FP rates, compute trapezoidal AUC
    raise NotImplementedError("Implement compute_roc_curve")
