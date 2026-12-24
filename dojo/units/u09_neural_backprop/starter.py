"""
Unit 09: Reverse-Mode Autograd Engine & 2-Layer MLP Backpropagation
Primary Sources:
  - Rumelhart, Hinton & Williams (1986), Nature 323:533-536
  - Andrej Karpathy (2020), micrograd (MIT License)
  - Goodfellow, Bengio & Courville (2016), Deep Learning, Chapter 6.5
  - UCI Optical Recognition of Handwritten Digits (ID 80)

Implement `Value` (scalar autograd DAG), `softmax_cross_entropy_and_grad`, and `MLPClassifier`.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Set, Tuple
import numpy as np


class Value:
    """
    Minimal reverse-mode scalar autograd node (micrograd architecture).
    Tracks forward value (`data`), accumulated gradient (`grad`), parents (`_prev`), and `_op`.
    """

    def __init__(self, data: float, _children: Tuple["Value", ...] = (), _op: str = "", label: str = "") -> None:
        self.data = float(data)
        self.grad = 0.0
        self._backward: Callable[[], None] = lambda: None
        self._prev: Tuple["Value", ...] = tuple(_children)
        self._op = _op
        self.label = label

    def __add__(self, other: "Value | float") -> "Value":
        # TODO: return out = Value(self.data + other.data, (self, other), "+")
        # and define out._backward accumulating (+=) self.grad and other.grad
        raise NotImplementedError("Implement Value.__add__")

    def __mul__(self, other: "Value | float") -> "Value":
        # TODO: return out = Value(self.data * other.data, (self, other), "*")
        # and define out._backward using product rule (+=)
        raise NotImplementedError("Implement Value.__mul__")

    def relu(self) -> "Value":
        # TODO: return out = Value(max(0, self.data), (self,), "ReLU")
        # and define out._backward gating gradient by (out.data > 0)
        raise NotImplementedError("Implement Value.relu")

    def backward(self) -> None:
        # TODO: build topological order of DAG, set self.grad = 1.0, and call _backward in reverse topo order
        raise NotImplementedError("Implement Value.backward")


def softmax_cross_entropy_and_grad(logits: np.ndarray, y: np.ndarray) -> Tuple[float, np.ndarray]:
    """
    Numerically stable multi-class Softmax Cross-Entropy loss and gradient w.r.t. logits.
    Args:
        logits: shape (n, C)
        y: integer class indices of shape (n,)
    Returns:
        (loss, dlogits) where dlogits has shape (n, C)
    """
    # TODO: subtract row-wise max for stability, compute probs, mean negative log-prob, and (probs - one_hot) / n
    raise NotImplementedError("Implement softmax_cross_entropy_and_grad")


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
        """Forward pass returning (logits, cache) for analytical backprop."""
        # TODO: z1 = X @ W1 + b1; h = relu(z1); logits = h @ W2 + b2
        raise NotImplementedError("Implement MLPClassifier.forward_cache")

    def backward(self, cache: Dict[str, np.ndarray], dlogits: np.ndarray) -> Dict[str, np.ndarray]:
        """Analytical backpropagation returning gradients {'dW1', 'db1', 'dW2', 'db2'} (including weight_decay)."""
        # TODO: propagate dlogits through W2, ReLU mask (z1 > 0), and W1
        raise NotImplementedError("Implement MLPClassifier.backward")

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MLPClassifier":
        # TODO: He-initialize W1 (sqrt(2/d_in)), Xavier-initialize W2 (sqrt(1/hidden_dim)),
        # run mini-batch SGD recording epoch loss and mean gradient norms
        raise NotImplementedError("Implement MLPClassifier.fit")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits, _ = self.forward_cache(X)
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_s = np.exp(shifted)
        return exp_s / np.sum(exp_s, axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        logits, _ = self.forward_cache(X)
        return np.argmax(logits, axis=1).astype(np.int64)
