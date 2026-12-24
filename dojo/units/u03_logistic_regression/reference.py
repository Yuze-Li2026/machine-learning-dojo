"""
Unit 03 Reference Implementation: Numerically Stable Logistic Regression & ROC Analysis
"""
from __future__ import annotations

from typing import List, Tuple
import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    pos = z >= 0
    out = np.empty_like(z, dtype=np.float64)
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def bce_loss_and_grad(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    b: float,
    lam: float = 0.0,
) -> Tuple[float, np.ndarray, float]:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    n = X.shape[0]
    logits = X @ w + float(b)
    # Numerically exact softplus form: log(1 + exp(z)) - y * z
    data_loss = float(np.mean(np.logaddexp(0.0, logits) - y * logits))
    reg_loss = 0.5 * float(lam) * float(w @ w)
    loss = data_loss + reg_loss

    probs = sigmoid(logits)
    diff = probs - y
    grad_w = (X.T @ diff) / n + float(lam) * w
    grad_b = float(np.mean(diff))
    return loss, grad_w, grad_b


class LogisticRegression:
    def __init__(self, lr: float = 0.2, epochs: int = 600, lam: float = 0.01) -> None:
        self.lr = lr
        self.epochs = epochs
        self.lam = lam
        self.w_: np.ndarray | None = None
        self.b_: float = 0.0
        self.loss_history_: List[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegression":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.w_ = np.zeros(X.shape[1], dtype=np.float64)
        self.b_ = 0.0
        self.loss_history_ = []

        for _ in range(self.epochs):
            loss, gw, gb = bce_loss_and_grad(X, y, self.w_, self.b_, self.lam)
            self.loss_history_.append(loss)
            self.w_ -= self.lr * gw
            self.b_ -= self.lr * gb

        final_loss, _, _ = bce_loss_and_grad(X, y, self.w_, self.b_, self.lam)
        self.loss_history_.append(final_loss)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.w_ is None:
            raise RuntimeError("Model must be fitted before predict_proba().")
        X = np.asarray(X, dtype=np.float64)
        return sigmoid(X @ self.w_ + self.b_)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(np.int64)


def compute_roc_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    order = np.argsort(-y_prob, kind="mergesort")
    y_sorted = y_true[order]
    p_sorted = y_prob[order]

    total_pos = float(np.sum(y_true == 1))
    total_neg = float(np.sum(y_true == 0))
    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)

    # Keep last index of each distinct score value
    distinct_idx = np.where(np.diff(p_sorted))[0]
    threshold_idxs = np.r_[distinct_idx, len(y_sorted) - 1]

    tpr = np.r_[0.0, tps[threshold_idxs] / max(total_pos, 1.0)]
    fpr = np.r_[0.0, fps[threshold_idxs] / max(total_neg, 1.0)]
    thresholds = np.r_[np.inf, p_sorted[threshold_idxs]]

    auc = float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) * 0.5))
    return fpr, tpr, thresholds, auc
