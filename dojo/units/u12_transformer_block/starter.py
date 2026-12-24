"""
Unit 12: Multi-Head Self-Attention & Complete Pre-LN Transformer Block
Primary Sources:
  - Vaswani et al. (2017), Attention Is All You Need, arXiv:1706.03762
  - Jimmy Lei Ba et al. (2016), Layer Normalization, arXiv:1607.06450
  - Dan Hendrycks & Kevin Gimpel (2016), GELUs, arXiv:1606.08415
  - Ruibin Xiong et al. (ICML 2020), Pre-LN vs Post-LN Transformer, arXiv:2002.04745
  - Harvard NLP, The Annotated Transformer (MIT License)

Implement all Transformer block primitives below using NumPy only.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple
import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax along `axis`."""
    # TODO: subtract max before exp and normalize
    raise NotImplementedError("Implement softmax")


def sinusoidal_positional_encoding(seq_len: int, d_model: int) -> np.ndarray:
    """Vaswani et al. (2017) Section 3.5 sinusoidal/cosine positional encoding (seq_len, d_model)."""
    # TODO: compute sin on even dims and cos on odd dims
    raise NotImplementedError("Implement sinusoidal_positional_encoding")


def scaled_dot_product_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    mask: Optional[np.ndarray] = None,
    scale: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vaswani et al. (2017) Eq. (1): softmax((Q K^T) / sqrt(d_k) + M) V."""
    # TODO: implement scaled dot-product attention with optional boolean mask (False -> -1e9)
    raise NotImplementedError("Implement scaled_dot_product_attention")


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
    """Multi-Head Self-Attention returning (output: (L, d_model), head_weights: (h, L, L))."""
    # TODO: project Q/K/V, split into num_heads, attend, concat heads, and project by W_O
    raise NotImplementedError("Implement multi_head_attention")


def layer_norm(
    X: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    eps: float = 1e-5,
) -> np.ndarray:
    """
    Ba et al. (2016) Layer Normalization along the last feature dimension:
        y = gamma * (x - mean) / sqrt(var + eps) + beta
    """
    # TODO: compute mean & variance along axis=-1 (keepdims=True) and apply affine scale/shift
    raise NotImplementedError("Implement layer_norm")


def gelu(x: np.ndarray) -> np.ndarray:
    """
    Hendrycks & Gimpel (2016) GELU tanh approximation:
        0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))
    """
    # TODO: implement GELU activation
    raise NotImplementedError("Implement gelu")


def transformer_block_forward(
    X: np.ndarray,
    weights: Dict[str, np.ndarray],
    num_heads: int,
    causal: bool = False,
    pre_ln: bool = True,
    scale: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Complete Transformer Block supporting both Pre-LN (Xiong et al. 2020) and Post-LN (Vaswani 2017).

    `weights` keys:
      - W_Q, W_K, W_V, W_O: (d_model, d_model)
      - ln1_gamma, ln1_beta, ln2_gamma, ln2_beta: (d_model,)
      - W_ff1: (d_model, d_ff), b_ff1: (d_ff,)
      - W_ff2: (d_ff, d_model), b_ff2: (d_model,)

    Pre-LN:
      H = X + MHA(LN1(X))
      Y = H + FFN_GELU(LN2(H))
    Post-LN:
      H = LN1(X + MHA(X))
      Y = LN2(H + FFN_GELU(H))

    Returns:
      (Y, head_weights)
    """
    # TODO: wire together layer_norm, multi_head_attention, residual connections, and 2-layer GELU FFN
    raise NotImplementedError("Implement transformer_block_forward")
