"""
Unit 09 Reference Implementation: Scalar Autograd DAG & Vectorized 2-Layer ReLU MLP
"""
from __future__ import annotations

from typing import Callable, Dict, List, Set, Tuple
import numpy as np


class Value:
    """Minimal reverse-mode scalar autograd node (micrograd architecture)."""

    def __init__(self, data: float, _children: Tuple["Value", ...] = (), _op: str = "", label: str = "") -> None:
        self.data = float(data)
        self.grad = 0.0
        self._backward: Callable[[], None] = lambda: None
        self._prev: Tuple["Value", ...] = tuple(_children)
        self._op = _op
        self.label = label

    def __add__(self, other: "Value | float") -> "Value":
        other_v = other if isinstance(other, Value) else Value(float(other))
        out = Value(self.data + other_v.data, (self, other_v), "+")

        def _backward() -> None:
            self.grad += out.grad
            other_v.grad += out.grad

        out._backward = _backward
        return out

    def __mul__(self, other: "Value | float") -> "Value":
        other_v = other if isinstance(other, Value) else Value(float(other))
        out = Value(self.data * other_v.data, (self, other_v), "*")

        def _backward() -> None:
            self.grad += other_v.data * out.grad
            other_v.grad += self.data * out.grad

        out._backward = _backward
        return out

    def relu(self) -> "Value":
        out = Value(self.data if self.data > 0.0 else 0.0, (self,), "ReLU")

        def _backward() -> None:
            self.grad += (1.0 if out.data > 0.0 else 0.0) * out.grad

        out._backward = _backward
        return out

    def backward(self) -> None:
        topo: List[Value] = []
        visited: Set[int] = set()

        def build(v: Value) -> None:
            if id(v) not in visited:
                visited.add(id(v))
                for child in v._prev:
                    build(child)
                topo.append(v)

        build(self)
        for node in topo:
            node.grad = 0.0
        self.grad = 1.0
        for node in reversed(topo):
            node._backward()


def softmax_cross_entropy_and_grad(logits: np.ndarray, y: np.ndarray) -> Tuple[float, np.ndarray]:
    logits = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    n = logits.shape[0]
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    log_probs = shifted - log_sum_exp
    probs = np.exp(log_probs)

    loss = float(-np.mean(log_probs[np.arange(n), y]))
    dlogits = probs.copy()
    dlogits[np.arange(n), y] -= 1.0
    dlogits /= n
    return loss, dlogits


class MLPClassifier:
    """Two-layer ReLU MLP trained via analytical backpropagation and mini-batch SGD."""

    def __init__(
        self,
        hidden_dim: int = 32,
        lr: float = 0.2,
        epochs: int = 45,
        batch_size: int = 64,
        weight_decay: float = 1e-3,
        seed: int = 42,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.seed = seed
        self.W1_: np.ndarray | None = None
        self.b1_: np.ndarray | None = None
        self.W2_: np.ndarray | None = None
        self.b2_: np.ndarray | None = None
        self.loss_history_: List[float] = []
        self.grad_norm_w1_: List[float] = []
        self.grad_norm_w2_: List[float] = []

    def forward_cache(self, X: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        assert self.W1_ is not None and self.b1_ is not None and self.W2_ is not None and self.b2_ is not None
        X = np.asarray(X, dtype=np.float64)
        z1 = X @ self.W1_ + self.b1_
        h = np.maximum(0.0, z1)
        logits = h @ self.W2_ + self.b2_
        return logits, {"X": X, "z1": z1, "h": h}

    def backward(self, cache: Dict[str, np.ndarray], dlogits: np.ndarray) -> Dict[str, np.ndarray]:
        assert self.W1_ is not None and self.W2_ is not None
        X, z1, h = cache["X"], cache["z1"], cache["h"]
        dW2 = h.T @ dlogits + self.weight_decay * self.W2_
        db2 = np.sum(dlogits, axis=0)
        dh = dlogits @ self.W2_.T
        dz1 = dh * (z1 > 0.0)
        dW1 = X.T @ dz1 + self.weight_decay * self.W1_
        db1 = np.sum(dz1, axis=0)
        return {"dW1": dW1, "db1": db1, "dW2": dW2, "db2": db2}

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MLPClassifier":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        n, d_in = X.shape
        n_classes = int(np.max(y)) + 1
        rng = np.random.default_rng(self.seed)

        self.W1_ = rng.normal(0.0, np.sqrt(2.0 / d_in), size=(d_in, self.hidden_dim))
        self.b1_ = np.zeros(self.hidden_dim, dtype=np.float64)
        self.W2_ = rng.normal(0.0, np.sqrt(1.0 / self.hidden_dim), size=(self.hidden_dim, n_classes))
        self.b2_ = np.zeros(n_classes, dtype=np.float64)

        self.loss_history_ = []
        self.grad_norm_w1_ = []
        self.grad_norm_w2_ = []

        for _ in range(self.epochs):
            perm = rng.permutation(n)
            g1_norms = []
            g2_norms = []
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                Xb, yb = X[idx], y[idx]
                logits, cache = self.forward_cache(Xb)
                _, dlogits = softmax_cross_entropy_and_grad(logits, yb)
                grads = self.backward(cache, dlogits)
                self.W1_ -= self.lr * grads["dW1"]
                self.b1_ -= self.lr * grads["db1"]
                self.W2_ -= self.lr * grads["dW2"]
                self.b2_ -= self.lr * grads["db2"]
                g1_norms.append(float(np.linalg.norm(grads["dW1"])))
                g2_norms.append(float(np.linalg.norm(grads["dW2"])))

            full_logits, _ = self.forward_cache(X)
            ce_loss, _ = softmax_cross_entropy_and_grad(full_logits, y)
            reg_loss = 0.5 * self.weight_decay * (float(np.sum(self.W1_ ** 2)) + float(np.sum(self.W2_ ** 2)))
            self.loss_history_.append(ce_loss + reg_loss)
            self.grad_norm_w1_.append(float(np.mean(g1_norms)))
            self.grad_norm_w2_.append(float(np.mean(g2_norms)))

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits, _ = self.forward_cache(X)
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_s = np.exp(shifted)
        return exp_s / np.sum(exp_s, axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        logits, _ = self.forward_cache(X)
        return np.argmax(logits, axis=1).astype(np.int64)
