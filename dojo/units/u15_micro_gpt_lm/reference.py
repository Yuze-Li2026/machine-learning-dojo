"""
Unit 15 Reference Implementation: End-to-End Micro-GPT Causal Attention LM
"""
from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np


class CharTokenizer:
    """Deterministic character-level vocabulary tokenizer."""

    def __init__(self, text: str) -> None:
        self.vocab: List[str] = sorted(set(text))
        self.stoi: Dict[str, int] = {ch: i for i, ch in enumerate(self.vocab)}
        self.itos: Dict[int, str] = {i: ch for i, ch in enumerate(self.vocab)}
        self.vocab_size: int = len(self.vocab)

    def encode(self, s: str) -> List[int]:
        return [self.stoi[ch] for ch in s if ch in self.stoi]

    def decode(self, ids: List[int]) -> str:
        return "".join(self.itos[int(i)] for i in ids)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=axis, keepdims=True)


def causal_lm_loss_and_grad(logits: np.ndarray, targets: np.ndarray) -> Tuple[float, np.ndarray]:
    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    B, T, V = logits.shape
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    probs = np.exp(log_probs)

    b_idx = np.arange(B)[:, None]
    t_idx = np.arange(T)[None, :]
    loss = float(-np.mean(log_probs[b_idx, t_idx, targets]))

    dlogits = probs.copy()
    dlogits[b_idx, t_idx, targets] -= 1.0
    dlogits /= float(B * T)
    return loss, dlogits


class MicroGPT:
    """Minimal Trainable Causal Self-Attention Language Model in pure NumPy."""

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
        idx = np.asarray(idx, dtype=np.int64)
        _, T = idx.shape
        p = self.params
        X = p["W_tok"][idx] + p["W_pos"][None, :T, :]  # (B, T, d)
        Q = X @ p["W_q"]
        K = X @ p["W_k"]
        V = X @ p["W_v"]

        scale = 1.0 / np.sqrt(float(self.d_model))
        scores = np.matmul(Q, np.swapaxes(K, -2, -1)) * scale  # (B, T, T)
        causal_mask = np.tril(np.ones((T, T), dtype=bool))[None, :, :]
        masked_scores = np.where(causal_mask, scores, -1e9)
        attn = _softmax(masked_scores, axis=-1)  # (B, T, T)
        ctx = np.matmul(attn, V)  # (B, T, d)
        H = X + ctx
        logits = H @ p["W_lm"] + p["b_lm"]

        cache = {
            "idx": idx,
            "X": X,
            "Q": Q,
            "K": K,
            "V": V,
            "attn": attn,
            "H": H,
        }
        return logits, cache

    def backward(self, cache: Dict[str, np.ndarray], dlogits: np.ndarray) -> Dict[str, np.ndarray]:
        p = self.params
        idx = cache["idx"]
        X, Q, K, V, attn, H = cache["X"], cache["Q"], cache["K"], cache["V"], cache["attn"], cache["H"]
        _, T, d = X.shape

        # LM head backward
        dW_lm = np.einsum("btd,btv->dv", H, dlogits)
        db_lm = np.sum(dlogits, axis=(0, 1))
        dH = dlogits @ p["W_lm"].T  # (B, T, d)

        # Residual split: H = X + ctx
        dX = dH.copy()
        dctx = dH

        # ctx = attn @ V
        dattn = np.matmul(dctx, np.swapaxes(V, -2, -1))  # (B, T, T)
        dV = np.matmul(np.swapaxes(attn, -2, -1), dctx)  # (B, T, d)

        # Exact Softmax Jacobian backward: dscores = attn * (dattn - sum(dattn * attn))
        dot = np.sum(dattn * attn, axis=-1, keepdims=True)
        dscores = attn * (dattn - dot)  # masked entries already have attn=0 -> zero grad!

        # scores = (Q @ K^T) / sqrt(d)
        scale = 1.0 / np.sqrt(float(d))
        dQ = np.matmul(dscores, K) * scale
        dK = np.matmul(np.swapaxes(dscores, -2, -1), Q) * scale

        # Linear projections Q = X @ W_q, K = X @ W_k, V = X @ W_v
        dW_q = np.einsum("bti,btj->ij", X, dQ)
        dW_k = np.einsum("bti,btj->ij", X, dK)
        dW_v = np.einsum("bti,btj->ij", X, dV)

        dX += dQ @ p["W_q"].T + dK @ p["W_k"].T + dV @ p["W_v"].T

        # Embedding gradients (MUST use np.add.at for repeated token IDs!)
        dW_pos = np.zeros_like(p["W_pos"])
        dW_pos[:T] = np.sum(dX, axis=0)
        dW_tok = np.zeros_like(p["W_tok"])
        np.add.at(dW_tok, idx, dX)

        return {
            "W_tok": dW_tok,
            "W_pos": dW_pos,
            "W_q": dW_q,
            "W_k": dW_k,
            "W_v": dW_v,
            "W_lm": dW_lm,
            "b_lm": db_lm,
        }

    def fit(
        self,
        token_ids: np.ndarray,
        steps: int = 160,
        batch_size: int = 32,
        lr: float = 0.035,
        seed: int = 42,
    ) -> "MicroGPT":
        ids = np.asarray(token_ids, dtype=np.int64)
        rng = np.random.default_rng(seed)
        T = self.block_size
        max_start = len(ids) - T - 1

        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.loss_history_ = []
        self.ppl_history_ = []

        for step in range(1, steps + 1):
            starts = rng.integers(0, max_start, size=batch_size)
            offsets = np.arange(T)[None, :]
            Xb = ids[starts[:, None] + offsets]
            Yb = ids[starts[:, None] + offsets + 1]

            logits, cache = self.forward_cache(Xb)
            loss, dlogits = causal_lm_loss_and_grad(logits, Yb)
            grads = self.backward(cache, dlogits)

            bc1 = 1.0 - (0.9 ** step)
            bc2 = 1.0 - (0.999 ** step)
            for k, param in self.params.items():
                g = grads[k]
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * (g ** 2)
                param -= lr * (m[k] / bc1) / (np.sqrt(v[k] / bc2) + 1e-8)

            if step == 1 or step % 4 == 0 or step == steps:
                self.loss_history_.append(float(loss))
                self.ppl_history_.append(float(np.exp(min(loss, 20.0))))

        return self

    def generate(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 60,
        temperature: float = 0.8,
        top_k: int = 12,
        seed: int = 42,
    ) -> List[int]:
        rng = np.random.default_rng(seed)
        seq = list(prompt_ids)
        temp = max(float(temperature), 1e-3)
        k = max(1, min(int(top_k), self.vocab_size))

        for _ in range(max_new_tokens):
            ctx = np.array([seq[-self.block_size :]], dtype=np.int64)
            logits, _ = self.forward_cache(ctx)
            last_logits = logits[0, -1, :] / temp
            if k < self.vocab_size:
                top_idx = np.argpartition(last_logits, -k)[-k:]
                masked = np.full_like(last_logits, -1e9)
                masked[top_idx] = last_logits[top_idx]
                last_logits = masked
            probs = _softmax(last_logits, axis=-1)
            next_id = int(rng.choice(self.vocab_size, p=probs))
            seq.append(next_id)
        return seq
