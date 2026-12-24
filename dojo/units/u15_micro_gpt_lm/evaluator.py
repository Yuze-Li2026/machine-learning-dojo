"""
Unit 15 Evaluator & Real Micro-GPT Perplexity / Attention / Sampling Trace Extractor.
Runs on authentic Tiny Shakespeare public-domain dramatic text corpus.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List
import numpy as np


def _softmax_1d(x: np.ndarray) -> np.ndarray:
    s = x - np.max(x)
    e = np.exp(s)
    return e / np.sum(e)


def evaluate(user_mod: Any, load_dataset: Callable[[str], Any], params: Dict[str, Any]) -> Dict[str, Any]:
    ds = load_dataset("tiny_shakespeare")
    raw_text: str = ds.raw_text
    # Train on first 28,000 authentic Shakespeare characters, evaluate on held-out slice [28000:32000]
    train_text = raw_text[:28000]
    val_text = raw_text[28000:32000]

    temperature = float(params.get("temperature", 0.7))
    top_k = int(params.get("top_k", 12))

    tests: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {}
    trace: Dict[str, Any] | None = None

    # Test 1: CharTokenizer round-trip fidelity
    tok_ok = False
    tok = None
    try:
        tok = user_mod.CharTokenizer(raw_text[:40000])
        sample_str = raw_text[:120]
        enc = tok.encode(sample_str)
        dec = tok.decode(enc)
        assert dec == sample_str, "Tokenizer decode(encode(s)) did not match original Shakespeare text"
        assert tok.vocab_size >= 50, f"Expected real Shakespeare vocab >= 50, got {tok.vocab_size}"
        tok_ok = True
        tests.append(
            {
                "id": "char_tokenizer",
                "name": "真实莎士比亚语料字符级分词器无损编解码校验",
                "passed": True,
                "message": f"词表大小 V={tok.vocab_size}，120 字符原文无损往返校验通过。",
            }
        )
    except Exception as e:
        tests.append(
            {
                "id": "char_tokenizer",
                "name": "真实莎士比亚语料字符级分词器无损编解码校验",
                "passed": False,
                "message": str(e),
            }
        )

    # Test 2: Full MicroGPT analytical backward pass numerical gradient check (including Attention Softmax & W_tok add.at!)
    grad_ok = False
    if tok_ok and tok is not None:
        try:
            gpt_chk = user_mod.MicroGPT(vocab_size=12, block_size=6, d_model=8, seed=7)
            # Deliberately include repeated token IDs (2, 2, 2) to verify np.add.at!
            X_chk = np.array([[2, 5, 2, 1, 2, 4], [0, 3, 3, 7, 2, 1]], dtype=np.int64)
            Y_chk = np.array([[5, 2, 1, 2, 4, 6], [3, 3, 7, 2, 1, 9]], dtype=np.int64)
            logits, cache = gpt_chk.forward_cache(X_chk)
            loss0, dlogits = user_mod.causal_lm_loss_and_grad(logits, Y_chk)
            grads = gpt_chk.backward(cache, dlogits)

            rng = np.random.default_rng(19)
            eps = 1e-6
            max_rel = 0.0
            worst_key = ""
            for pname in ("W_tok", "W_pos", "W_q", "W_k", "W_v", "W_lm", "b_lm"):
                P = gpt_chk.params[pname]
                G = grads[pname]
                assert G.shape == P.shape, f"Gradient shape mismatch for {pname}"
                coords = [tuple(int(rng.integers(0, s)) for s in P.shape) for _ in range(6)]
                if pname == "W_tok":
                    # Explicitly include repeated token ID 2 (appears 4 times in X_chk!) to enforce np.add.at
                    coords = [(2, 0), (2, 3), (3, 1)] + coords
                for idx in coords:
                    orig = P[idx]
                    P[idx] = orig + eps
                    lp, _ = user_mod.causal_lm_loss_and_grad(gpt_chk.forward_cache(X_chk)[0], Y_chk)
                    P[idx] = orig - eps
                    lm, _ = user_mod.causal_lm_loss_and_grad(gpt_chk.forward_cache(X_chk)[0], Y_chk)
                    P[idx] = orig
                    num = (lp - lm) / (2 * eps)
                    rel = abs(float(G[idx]) - num) / (abs(num) + abs(float(G[idx])) + 1e-8)
                    if rel > max_rel:
                        max_rel = rel
                        worst_key = pname

            assert max_rel < 1e-5, f"MicroGPT analytical backprop mismatch on {worst_key}: max_rel={max_rel:.2e}"
            grad_ok = True
            tests.append(
                {
                    "id": "microgpt_gradcheck",
                    "name": "Micro-GPT 全参数（含自注意力 Softmax 雅可比与词嵌入 add.at）数值梯度校验",
                    "passed": True,
                    "message": f"全部 7 组参数 (W_tok/W_pos/W_q/W_k/W_v/W_lm/b_lm) 最大相对误差={max_rel:.2e} (<1e-5).",
                }
            )
        except Exception as e:
            tests.append(
                {
                    "id": "microgpt_gradcheck",
                    "name": "Micro-GPT 全参数（含自注意力 Softmax 雅可比与词嵌入 add.at）数值梯度校验",
                    "passed": False,
                    "message": str(e),
                }
            )
    else:
        tests.append(
            {
                "id": "microgpt_gradcheck",
                "name": "Micro-GPT 全参数（含自注意力 Softmax 雅可比与词嵌入 add.at）数值梯度校验",
                "passed": False,
                "message": "Skipped because CharTokenizer failed.",
            }
        )

    # Test 3: End-to-End Training on Real Tiny Shakespeare + Perplexity Drop + Top-k Temperature Decoding
    if grad_ok and tok is not None:
        try:
            tr_ids = np.array(tok.encode(train_text), dtype=np.int64)
            va_ids = np.array(tok.encode(val_text), dtype=np.int64)

            gpt = user_mod.MicroGPT(vocab_size=tok.vocab_size, block_size=16, d_model=24, seed=42)
            gpt.fit(tr_ids, steps=160, batch_size=32, lr=0.035, seed=42)

            # Evaluate held-out validation loss & perplexity on real unseen Shakespeare dialogue
            T = gpt.block_size
            n_val_seq = min(80, (len(va_ids) - T - 1) // T)
            val_x = np.stack([va_ids[i * T : i * T + T] for i in range(n_val_seq)])
            val_y = np.stack([va_ids[i * T + 1 : i * T + T + 1] for i in range(n_val_seq)])
            val_logits, _ = gpt.forward_cache(val_x)
            val_loss, _ = user_mod.causal_lm_loss_and_grad(val_logits, val_y)
            val_ppl = float(np.exp(min(val_loss, 20.0)))
            random_ppl = float(tok.vocab_size)
            assert val_ppl < 20.0, f"Expected trained Micro-GPT val perplexity < 20.0 (random={random_ppl:.1f}), got {val_ppl:.2f}"

            # Real autoregressive sampling from iconic opening line of Tiny Shakespeare
            prompt_str = "First Citizen:\nB"
            prompt_ids = tok.encode(prompt_str)
            gen_ids = gpt.generate(prompt_ids, max_new_tokens=64, temperature=temperature, top_k=top_k, seed=42)
            assert len(gen_ids) == len(prompt_ids) + 64
            generated_text = tok.decode(gen_ids)

            tests.append(
                {
                    "id": "shakespeare_lm_train",
                    "name": "真实莎士比亚语料端到端困惑度收敛与自回归解码校验",
                    "passed": True,
                    "message": f"验证困惑度 PPL 从随机基线 {random_ppl:.1f} 降至 {val_ppl:.2f} (Val Loss={val_loss:.3f})，成功解码生成 64 字符。",
                }
            )

            # Extract real Causal Attention matrix over the 16-char Shakespeare prompt
            ctx_arr = np.array([prompt_ids[-T:]], dtype=np.int64)
            p_logits, p_cache = gpt.forward_cache(ctx_arr)
            attn_mat = p_cache["attn"][0]  # (T, T)
            prompt_tokens = [tok.itos[int(c)].replace("\n", "↵").replace(" ", "␣") for c in ctx_arr[0]]
            attn_cells = [
                [col, row, round(float(attn_mat[row, col]), 4)]
                for row in range(len(prompt_tokens))
                for col in range(len(prompt_tokens))
            ]

            # Next-token probability distribution at the end of prompt under learner's temperature
            next_probs = _softmax_1d(p_logits[0, -1, :] / max(temperature, 1e-3))
            top8_idx = np.argsort(-next_probs)[:8]
            next_top8 = [
                {
                    "token": tok.itos[int(i)].replace("\n", "↵").replace(" ", "␣"),
                    "prob": round(float(next_probs[i]) * 100.0, 2),
                }
                for i in top8_idx
            ]

            n_params = int(sum(v.size for v in gpt.params.values()))
            metrics = {
                "随机基线困惑度 (V)": f"{random_ppl:.1f}",
                "训练后验证困惑度 (PPL)": round(val_ppl, 2),
                "验证集交叉熵损失": round(val_loss, 3),
                "Micro-GPT 总参数量": n_params,
            }

            trace = {
                "kind": "micro_gpt_lm_viz",
                "temperature": temperature,
                "top_k": top_k,
                "steps": [1 + i * 4 for i in range(len(gpt.loss_history_))],
                "loss_history": [round(float(v), 4) for v in gpt.loss_history_],
                "ppl_history": [round(float(v), 2) for v in gpt.ppl_history_],
                "prompt_tokens": prompt_tokens,
                "attn_cells": attn_cells,
                "next_top8": next_top8,
                "prompt_text": prompt_str,
                "generated_text": generated_text,
            }
        except Exception as e:
            tests.append(
                {
                    "id": "shakespeare_lm_train",
                    "name": "真实莎士比亚语料端到端困惑度收敛与自回归解码校验",
                    "passed": False,
                    "message": str(e),
                }
            )
    else:
        tests.append(
            {
                "id": "shakespeare_lm_train",
                "name": "真实莎士比亚语料端到端困惑度收敛与自回归解码校验",
                "passed": False,
                "message": "Skipped because MicroGPT gradcheck failed.",
            }
        )

    return {"tests": tests, "metrics": metrics, "trace": trace}
