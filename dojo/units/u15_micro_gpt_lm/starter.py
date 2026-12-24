"""
Unit 15 Capstone: End-to-End Micro-GPT Causal Attention Language Model
Primary Sources:
  - Y. Bengio et al. (2003), A Neural Probabilistic Language Model, JMLR
  - A. Vaswani et al. (2017), Attention Is All You Need, arXiv:1706.03762
  - A. Radford et al. (2019), Language Models are Unsupervised Multitask Learners (GPT-2)
  - A. Karpathy (2023), nanoGPT (MIT License) & Tiny Shakespeare Public Domain Corpus

Implement CharTokenizer, causal_lm_loss_and_grad, and MicroGPT (with full analytical
backpropagation through Causal Self-Attention + Embeddings + Top-k Temperature Decoding).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np


class CharTokenizer:
    """Deterministic character-level vocabulary tokenizer."""

    def __init__(self, text: str) -> None:
        self.vocab: List[str] = sorted(set(text))
        self.stoi: Dict[str, int] = {ch: i for i, ch in enumerate(self.vocab)}
        self.itos: Dict[int, str] = {i: ch for i, ch in enumerate(self.vocab)}
        self.vocab_size: int = len(self.vocab)

    def encode(self, s: str) -> List[int]:
        # TODO: map each character in s to its integer token ID
        raise NotImplementedError("Implement CharTokenizer.encode")

    def decode(self, ids: List[int]) -> str:
        # TODO: join mapped characters back into a string
        raise NotImplementedError("Implement CharTokenizer.decode")


def causal_lm_loss_and_grad(logits: np.ndarray, targets: np.ndarray) -> Tuple[float, np.ndarray]:
    """
    Numerically stable sequence Cross-Entropy loss over all (B, T) token positions.
    Args:
        logits: shape (B, T, V)
        targets: integer next-token IDs of shape (B, T)
    Returns:
        (loss, dlogits) where dlogits has shape (B, T, V)
    """
    # TODO: subtract max along axis=-1, compute mean NLL across B*T positions, and (probs - one_hot) / (B*T)
    raise NotImplementedError("Implement causal_lm_loss_and_grad")


class MicroGPT:
    """
    Minimal Trainable Causal Self-Attention Language Model in pure NumPy:
      X = W_tok[idx] + W_pos[:T]                      # (B, T, d)
      Q, K, V = X @ W_q, X @ W_k, X @ W_v             # (B, T, d)
      S = (Q @ K^T) / sqrt(d) + causal_mask           # (B, T, T)
      A = softmax(S, axis=-1)                         # (B, T, T)
      H = X + A @ V                                   # Residual connection (B, T, d)
      logits = H @ W_lm + b_lm                        # (B, T, V)
    """

    def __init__(self, vocab_size: int, block_size: int = 16, d_model: int = 24, seed: int = 42) -> None:
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.d_model = d_model
        rng = np.random.default_rng(seed)
        s = 1.0 / np.sqrt(d_model)
        self.params: Dict[str, np.ndarray] = {
            "W_tok": rng.normal(0.0, 0.25, size=(vocab_size, d_model)),
            "W_pos": rng.normal(0.0, 0.15, size=(block_size, d_model)),
            "W_q": rng.normal(0.0, s, size=(d_model, d_model)),
            "W_k": rng.normal(0.0, s, size=(d_model, d_model)),
            "W_v": rng.normal(0.0, s, size=(d_model, d_model)),
            "W_lm": rng.normal(0.0, s, size=(d_model, vocab_size)),
            "b_lm": np.zeros(vocab_size, dtype=np.float64),
        }
        self.loss_history_: List[float] = []
        self.ppl_history_: List[float] = []

    def forward_cache(self, idx: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Forward pass for integer token batch `idx` of shape (B, T), T <= block_size."""
        # TODO: compute embeddings, Q/K/V, causally masked scaled attention, residual H, logits, and return (logits, cache)
        raise NotImplementedError("Implement MicroGPT.forward_cache")

    def backward(self, cache: Dict[str, np.ndarray], dlogits: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Exact analytical backpropagation through LM head, residual stream,
        causal attention Softmax Jacobian, Q/K/V projections, and embeddings (use np.add.at for W_tok!).
        Returns dict matching keys & shapes of self.params.
        """
        # TODO: implement exact analytical gradients for all 7 parameter tensors
        raise NotImplementedError("Implement MicroGPT.backward")

    def fit(
        self,
        token_ids: np.ndarray,
        steps: int = 160,
        batch_size: int = 32,
        lr: float = 0.035,
        seed: int = 42,
    ) -> "MicroGPT":
        """Train end-to-end on next-character prediction using Adam, recording loss & perplexity."""
        # TODO: sample random contiguous blocks (x = ids[i:i+T], y = ids[i+1:i+T+1]),
        # compute forward_cache, causal_lm_loss_and_grad, backward, and update self.params with Adam
        raise NotImplementedError("Implement MicroGPT.fit")

    def generate(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 60,
        temperature: float = 0.8,
        top_k: int = 12,
        seed: int = 42,
    ) -> List[int]:
        """Autoregressively decode `max_new_tokens` using Temperature Scaling and Top-k truncation."""
        # TODO: slice context to last block_size tokens, scale final-step logits by 1/temperature,
        # keep top-k logits (mask others to -inf), sample next token, and append
        raise NotImplementedError("Implement MicroGPT.generate")
