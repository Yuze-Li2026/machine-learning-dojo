"""
Unit 11: 2D Convolution, MaxPool2D & Analytical CNN Backpropagation (LeNet Core)
Primary Sources:
  - LeCun, Bottou, Bengio & Haffner (1998), Proceedings of the IEEE (LeNet-5)
  - Goodfellow, Bengio & Courville (2016), Deep Learning, Chapter 9
  - Dive into Deep Learning (d2l.ai), Chapter 7
  - UCI Optical Recognition of Handwritten Digits (ID 80, 8x8 bitmaps)

Implement vectorized conv2d_forward/backward, maxpool2d_forward/backward, and MiniLeNet using NumPy only.
"""
from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np


def conv2d_forward(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Valid 2D cross-correlation (stride=1, padding=0).
    Args:
        X: shape (N, C_in, H, W_in)
        W: shape (C_out, C_in, kH, kW)
        b: shape (C_out,)
    Returns:
        out: shape (N, C_out, H - kH + 1, W_in - kW + 1)
    Tip: Loop only over (u, v) in (kH, kW) and use np.tensordot / np.einsum for fast vectorization!
    """
    # TODO: implement vectorized valid 2D convolution
    raise NotImplementedError("Implement conv2d_forward")


def conv2d_backward(
    dout: np.ndarray,
    X: np.ndarray,
    W: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact analytical backward pass for valid 2D cross-correlation.
    Args:
        dout: upstream gradient dL/dout, shape (N, C_out, H_out, W_out)
        X: forward input, shape (N, C_in, H, W_in)
        W: forward kernels, shape (C_out, C_in, kH, kW)
    Returns:
        (dX, dW, db) matching the shapes of (X, W, b)
    """
    # TODO: compute db, dW, and accumulate dX over kernel offsets (u, v)
    raise NotImplementedError("Implement conv2d_backward")


def maxpool2d_forward(X: np.ndarray, pool_size: int = 2) -> Tuple[np.ndarray, Dict[str, object]]:
    """
    Non-overlapping 2D max pooling with stride = pool_size.
    Args:
        X: shape (N, C, H, W) where H and W are divisible by pool_size
    Returns:
        (out, cache) where out has shape (N, C, H // pool_size, W // pool_size)
    """
    # TODO: reshape into (N, C, H//p, p, W//p, p), take max, and store mask/indices in cache
    raise NotImplementedError("Implement maxpool2d_forward")


def maxpool2d_backward(dout: np.ndarray, cache: Dict[str, object]) -> np.ndarray:
    """Route upstream gradient dout strictly to the argmax element in each pooling window."""
    # TODO: scatter dout back to input shape X.shape using cached argmax mask
    raise NotImplementedError("Implement maxpool2d_backward")


class MiniLeNet:
    """
    Lightweight LeNet-style CNN for 8x8 NIST handwritten digits:
        Input (N, 1, 8, 8)
        -> Conv2D(1 -> n_filters, 3x3) => (N, F, 6, 6)
        -> ReLU
        -> MaxPool2D(2x2)              => (N, F, 3, 3)
        -> Flatten                     => (N, 9 * F)
        -> Linear(9 * F -> 10)
    """

    def __init__(self, n_filters: int = 6, lr: float = 0.025, epochs: int = 22, batch_size: int = 64, seed: int = 42) -> None:
        self.n_filters = n_filters
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.W_conv_: np.ndarray | None = None
        self.b_conv_: np.ndarray | None = None
        self.W_fc_: np.ndarray | None = None
        self.b_fc_: np.ndarray | None = None
        self.loss_history_: List[float] = []

    def forward_inspect(self, X_img: np.ndarray) -> Dict[str, np.ndarray]:
        """Forward pass returning intermediate tensors: conv_out, relu_out, pool_out, logits, probs."""
        # TODO: run Conv2D -> ReLU -> MaxPool2D -> Flatten -> Linear -> Softmax
        raise NotImplementedError("Implement MiniLeNet.forward_inspect")

    def fit(self, X_img: np.ndarray, y: np.ndarray) -> "MiniLeNet":
        # TODO: initialize weights (He init), train via mini-batch Adam/SGD using conv2d_backward & maxpool2d_backward
        raise NotImplementedError("Implement MiniLeNet.fit")

    def predict(self, X_img: np.ndarray) -> np.ndarray:
        out = self.forward_inspect(X_img)
        return np.argmax(out["logits"], axis=1).astype(np.int64)
