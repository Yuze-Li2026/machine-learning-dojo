"""
Unit 12 Reference Implementation: Multi-Head Attention, LayerNorm, GELU & Pre-LN Transformer Block
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple
import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    shifted = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=axis, keepdims=True)


def sinusoidal_positional_encoding(seq_len: int, d_model: int) -> np.ndarray:
    pos = np.arange(seq_len, dtype=np.float64)[:, None]
    div_idx = np.arange(0, d_model, 2, dtype=np.float64)
    div_term = np.exp(-np.log(10000.0) * (div_idx / d_model))
    pe = np.zeros((seq_len, d_model), dtype=np.float64)
    pe[:, 0::2] = np.sin(pos * div_term)
    if d_model > 1:
        pe[:, 1::2] = np.cos(pos * div_term[: pe[:, 1::2].shape[1]])
    return pe


def scaled_dot_product_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    mask: Optional[np.ndarray] = None,
    scale: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    Q = np.asarray(Q, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    d_k = Q.shape[-1]
    scores = np.matmul(Q, np.swapaxes(K, -2, -1))
    if scale:
        scores = scores / np.sqrt(float(d_k))
    if mask is not None:
        mask_arr = np.asarray(mask, dtype=bool)
        scores = np.where(mask_arr, scores, -1e9)
    attn_weights = softmax(scores, axis=-1)
    output = np.matmul(attn_weights, V)
    return output, attn_weights


def multi_head_attention(
    X: np.ndarray,
    W_Q: np.ndarray,
    W_K: np.ndarray,
    W_V: np.ndarray,
    W_O: np.ndarray,
    num_heads: int,
    causal: bool = False,
    scale: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=np.float64)
    seq_len, d_model = X.shape
    if d_model % num_heads != 0:
        raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads}).")
    d_k = d_model // num_heads

    Q = (X @ W_Q).reshape(seq_len, num_heads, d_k).transpose(1, 0, 2)
    K = (X @ W_K).reshape(seq_len, num_heads, d_k).transpose(1, 0, 2)
    V = (X @ W_V).reshape(seq_len, num_heads, d_k).transpose(1, 0, 2)

    mask = None
    if causal:
        mask = np.tril(np.ones((seq_len, seq_len), dtype=bool))[None, :, :]

    head_out, head_weights = scaled_dot_product_attention(Q, K, V, mask=mask, scale=scale)
    concat = head_out.transpose(1, 0, 2).reshape(seq_len, d_model)
    output = concat @ W_O
    return output, head_weights


def layer_norm(
    X: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    eps: float = 1e-5,
) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    mu = np.mean(X, axis=-1, keepdims=True)
    var = np.var(X, axis=-1, keepdims=True)
    normed = (X - mu) / np.sqrt(var + float(eps))
    return normed * gamma + beta


def gelu(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    c = np.sqrt(2.0 / np.pi)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * (x ** 3))))


def _ffn(X: np.ndarray, weights: Dict[str, np.ndarray]) -> np.ndarray:
    h = gelu(X @ weights["W_ff1"] + weights["b_ff1"])
    return h @ weights["W_ff2"] + weights["b_ff2"]


def transformer_block_forward(
    X: np.ndarray,
    weights: Dict[str, np.ndarray],
    num_heads: int,
    causal: bool = False,
    pre_ln: bool = True,
    scale: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    if pre_ln:
        x_norm1 = layer_norm(X, weights["ln1_gamma"], weights["ln1_beta"])
        attn_out, head_weights = multi_head_attention(
            x_norm1,
            weights["W_Q"],
            weights["W_K"],
            weights["W_V"],
            weights["W_O"],
            num_heads=num_heads,
            causal=causal,
            scale=scale,
        )
        H = X + attn_out
        h_norm2 = layer_norm(H, weights["ln2_gamma"], weights["ln2_beta"])
        Y = H + _ffn(h_norm2, weights)
        return Y, head_weights

    attn_out, head_weights = multi_head_attention(
        X,
        weights["W_Q"],
        weights["W_K"],
        weights["W_V"],
        weights["W_O"],
        num_heads=num_heads,
        causal=causal,
        scale=scale,
    )
    H = layer_norm(X + attn_out, weights["ln1_gamma"], weights["ln1_beta"])
    Y = layer_norm(H + _ffn(H, weights), weights["ln2_gamma"], weights["ln2_beta"])
    return Y, head_weights
