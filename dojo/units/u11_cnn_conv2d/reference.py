"""
Unit 11 Reference Implementation: Vectorized Conv2D, MaxPool2D & MiniLeNet
"""
from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np


def conv2d_forward(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    N, _, H, W_in = X.shape
    C_out, _, kH, kW = W.shape
    H_out = H - kH + 1
    W_out = W_in - kW + 1
    out = np.zeros((N, C_out, H_out, W_out), dtype=np.float64)
    for u in range(kH):
        for v in range(kW):
            patch = X[:, :, u : u + H_out, v : v + W_out]  # (N, C_in, H_out, W_out)
            out += np.einsum("nciy,oc->noiy", patch, W[:, :, u, v])
    out += b[None, :, None, None]
    return out


def conv2d_backward(
    dout: np.ndarray,
    X: np.ndarray,
    W: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    dout = np.asarray(dout, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    _, _, H_out, W_out = dout.shape
    _, _, kH, kW = W.shape

    db = np.sum(dout, axis=(0, 2, 3))
    dW = np.zeros_like(W, dtype=np.float64)
    dX = np.zeros_like(X, dtype=np.float64)

    for u in range(kH):
        for v in range(kW):
            patch = X[:, :, u : u + H_out, v : v + W_out]
            dW[:, :, u, v] = np.einsum("noiy,nciy->oc", dout, patch)
            dX[:, :, u : u + H_out, v : v + W_out] += np.einsum("noiy,oc->nciy", dout, W[:, :, u, v])

    return dX, dW, db


def maxpool2d_forward(X: np.ndarray, pool_size: int = 2) -> Tuple[np.ndarray, Dict[str, object]]:
    X = np.asarray(X, dtype=np.float64)
    N, C, H, W = X.shape
    p = int(pool_size)
    H_out, W_out = H // p, W // p
    blocks = X.reshape(N, C, H_out, p, W_out, p).transpose(0, 1, 2, 4, 3, 5).reshape(N, C, H_out, W_out, p * p)
    argmax = np.argmax(blocks, axis=-1)
    out = np.max(blocks, axis=-1)
    cache = {"input_shape": X.shape, "pool_size": p, "argmax": argmax}
    return out, cache


def maxpool2d_backward(dout: np.ndarray, cache: Dict[str, object]) -> np.ndarray:
    dout = np.asarray(dout, dtype=np.float64)
    N, C, H, W = cache["input_shape"]  # type: ignore[misc]
    p = int(cache["pool_size"])  # type: ignore[arg-type]
    argmax = cache["argmax"]  # type: ignore[assignment]
    H_out, W_out = H // p, W // p

    dblocks = np.zeros((N, C, H_out, W_out, p * p), dtype=np.float64)
    grid_n, grid_c, grid_h, grid_w = np.meshgrid(
        np.arange(N), np.arange(C), np.arange(H_out), np.arange(W_out), indexing="ij"
    )
    dblocks[grid_n, grid_c, grid_h, grid_w, argmax] = dout
    return dblocks.reshape(N, C, H_out, W_out, p, p).transpose(0, 1, 2, 4, 3, 5).reshape(N, C, H, W)


def _softmax(logits: np.ndarray) -> np.ndarray:
    s = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(s)
    return e / np.sum(e, axis=1, keepdims=True)


class MiniLeNet:
    """Lightweight LeNet-style CNN for 8x8 NIST handwritten digits."""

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
        assert self.W_conv_ is not None and self.b_conv_ is not None
        assert self.W_fc_ is not None and self.b_fc_ is not None
        conv_out = conv2d_forward(X_img, self.W_conv_, self.b_conv_)
        relu_out = np.maximum(0.0, conv_out)
        pool_out, pool_cache = maxpool2d_forward(relu_out, pool_size=2)
        flat = pool_out.reshape(X_img.shape[0], -1)
        logits = flat @ self.W_fc_ + self.b_fc_
        probs = _softmax(logits)
        return {
            "conv_out": conv_out,
            "relu_out": relu_out,
            "pool_out": pool_out,
            "pool_cache": pool_cache,  # type: ignore[dict-item]
            "flat": flat,
            "logits": logits,
            "probs": probs,
        }

    def fit(self, X_img: np.ndarray, y: np.ndarray) -> "MiniLeNet":
        X_img = np.asarray(X_img, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        n = X_img.shape[0]
        n_classes = int(np.max(y)) + 1
        rng = np.random.default_rng(self.seed)

        self.W_conv_ = rng.normal(0.0, np.sqrt(2.0 / 9.0), size=(self.n_filters, 1, 3, 3))
        self.b_conv_ = np.zeros(self.n_filters, dtype=np.float64)
        fc_in = self.n_filters * 3 * 3
        self.W_fc_ = rng.normal(0.0, np.sqrt(2.0 / fc_in), size=(fc_in, n_classes))
        self.b_fc_ = np.zeros(n_classes, dtype=np.float64)

        params = {
            "W_conv": self.W_conv_,
            "b_conv": self.b_conv_,
            "W_fc": self.W_fc_,
            "b_fc": self.b_fc_,
        }
        m = {k: np.zeros_like(v) for k, v in params.items()}
        v = {k: np.zeros_like(v) for k, v in params.items()}
        t = 0
        self.loss_history_ = []

        for _ in range(self.epochs):
            perm = rng.permutation(n)
            for s in range(0, n, self.batch_size):
                idx = perm[s : s + self.batch_size]
                Xb, yb = X_img[idx], y[idx]
                nb = Xb.shape[0]

                fwd = self.forward_inspect(Xb)
                probs = fwd["probs"]
                dlogits = probs.copy()
                dlogits[np.arange(nb), yb] -= 1.0
                dlogits /= nb

                dW_fc = fwd["flat"].T @ dlogits + 1e-3 * self.W_fc_
                db_fc = np.sum(dlogits, axis=0)
                dflat = dlogits @ self.W_fc_.T
                dpool = dflat.reshape(fwd["pool_out"].shape)
                drelu = maxpool2d_backward(dpool, fwd["pool_cache"])  # type: ignore[arg-type]
                dconv = drelu * (fwd["conv_out"] > 0.0)
                _, dW_conv, db_conv = conv2d_backward(dconv, Xb, self.W_conv_)
                dW_conv += 1e-3 * self.W_conv_

                grads = {"W_conv": dW_conv, "b_conv": db_conv, "W_fc": dW_fc, "b_fc": db_fc}
                t += 1
                bc1 = 1.0 - (0.9 ** t)
                bc2 = 1.0 - (0.999 ** t)
                for k, p in params.items():
                    g = grads[k]
                    m[k] = 0.9 * m[k] + 0.1 * g
                    v[k] = 0.999 * v[k] + 0.001 * (g ** 2)
                    p -= self.lr * (m[k] / bc1) / (np.sqrt(v[k] / bc2) + 1e-8)

            full_probs = self.forward_inspect(X_img)["probs"]
            loss = float(-np.mean(np.log(np.clip(full_probs[np.arange(n), y], 1e-12, 1.0))))
            self.loss_history_.append(loss)

        return self

    def predict(self, X_img: np.ndarray) -> np.ndarray:
        return np.argmax(self.forward_inspect(X_img)["logits"], axis=1).astype(np.int64)
