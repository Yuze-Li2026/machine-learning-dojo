"""
Unit 12 Evaluator & Real Transformer Block / Pre-LN vs Post-LN Residual Stream Trace Extractor.
Uses real NIST 8-row-patch sequences from UCI Digits (ID 80), Vaswani et al. (2017) Footnote 4,
and Xiong et al. (ICML 2020) 8-layer Pre-LN vs Post-LN residual stream analysis.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List
import numpy as np


def _row_entropy(probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-12, 1.0)
    return float(np.mean(-np.sum(p * np.log2(p), axis=-1)))


def _make_block_weights(d_model: int, d_ff: int, rng: np.random.Generator) -> Dict[str, np.ndarray]:
    s_attn = 1.0 / np.sqrt(d_model)
    return {
        "W_Q": rng.normal(0.0, s_attn, size=(d_model, d_model)),
        "W_K": rng.normal(0.0, s_attn, size=(d_model, d_model)),
        "W_V": rng.normal(0.0, s_attn, size=(d_model, d_model)),
        "W_O": rng.normal(0.0, s_attn, size=(d_model, d_model)),
        "ln1_gamma": np.ones(d_model, dtype=np.float64),
        "ln1_beta": np.zeros(d_model, dtype=np.float64),
        "ln2_gamma": np.ones(d_model, dtype=np.float64),
        "ln2_beta": np.zeros(d_model, dtype=np.float64),
        "W_ff1": rng.normal(0.0, np.sqrt(2.0 / d_model), size=(d_model, d_ff)),
        "b_ff1": np.zeros(d_ff, dtype=np.float64),
        "W_ff2": rng.normal(0.0, np.sqrt(1.0 / d_ff), size=(d_ff, d_model)),
        "b_ff2": np.zeros(d_model, dtype=np.float64),
    }


def evaluate(user_mod: Any, load_dataset: Callable[[str], Any], params: Dict[str, Any]) -> Dict[str, Any]:
    ds = load_dataset("uci_digits")
    causal_raw = params.get("causal", False)
    causal = str(causal_raw).lower() == "true" if isinstance(causal_raw, str) else bool(causal_raw)
    scale_raw = params.get("scale", True)
    scale = str(scale_raw).lower() != "false" if isinstance(scale_raw, str) else bool(scale_raw)
    sample_digit = int(params.get("sample_digit", 8)) % 10

    tests: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {}
    trace: Dict[str, Any] | None = None

    # Test 1: Sinusoidal Positional Encoding
    pe_ok = False
    try:
        pe = user_mod.sinusoidal_positional_encoding(16, 32)
        assert pe.shape == (16, 32)
        assert float(np.max(np.abs(pe[0, 0::2]))) < 1e-12
        assert float(np.max(np.abs(pe[0, 1::2] - 1.0))) < 1e-12
        assert float(np.max(np.abs(pe[:, 0::2] ** 2 + pe[:, 1::2] ** 2 - 1.0))) < 1e-12
        pe_ok = True
        tests.append(
            {
                "id": "positional_encoding",
                "name": "Vaswani §3.5 正弦/余弦位置编码精确校验",
                "passed": True,
                "message": "PE(0, 2i)=0, PE(0, 2i+1)=1, 全部频带满足 sin² + cos² = 1.",
            }
        )
    except Exception as e:
        tests.append(
            {
                "id": "positional_encoding",
                "name": "Vaswani §3.5 正弦/余弦位置编码精确校验",
                "passed": False,
                "message": str(e),
            }
        )

    # Test 2: Scaled Dot-Product Attention & Causal Masking
    sdpa_ok = False
    try:
        rng = np.random.default_rng(2017)
        Q = rng.normal(0.0, 1.0, size=(8, 16))
        K = rng.normal(0.0, 1.0, size=(8, 16))
        V = rng.normal(0.0, 1.0, size=(8, 16))
        out, attn = user_mod.scaled_dot_product_attention(Q, K, V, mask=None, scale=True)
        assert out.shape == (8, 16) and attn.shape == (8, 8)
        row_err = float(np.max(np.abs(np.sum(attn, axis=-1) - 1.0)))
        assert row_err < 1e-10
        cmask = np.tril(np.ones((8, 8), dtype=bool))
        _, attn_c = user_mod.scaled_dot_product_attention(Q, K, V, mask=cmask, scale=True)
        upper = float(np.max(np.abs(attn_c[np.triu_indices(8, k=1)])))
        assert upper < 1e-8, f"Causal mask leaked future positions (max upper={upper:.2e})"
        sdpa_ok = True
        tests.append(
            {
                "id": "sdpa_conservation",
                "name": "缩放点积注意力概率守恒与因果掩码零泄露校验",
                "passed": True,
                "message": f"行概率和误差={row_err:.1e}, 上三角最大泄露={upper:.1e}.",
            }
        )
    except Exception as e:
        tests.append(
            {
                "id": "sdpa_conservation",
                "name": "缩放点积注意力概率守恒与因果掩码零泄露校验",
                "passed": False,
                "message": str(e),
            }
        )

    # Test 3: LayerNorm & GELU exact mathematical properties
    ln_gelu_ok = False
    try:
        rng = np.random.default_rng(2016)
        X_ln = rng.normal(5.0, 3.0, size=(8, 16))
        y_ln = user_mod.layer_norm(X_ln, np.ones(16), np.zeros(16), eps=1e-5)
        mean_err = float(np.max(np.abs(np.mean(y_ln, axis=-1))))
        var_err = float(np.max(np.abs(np.var(y_ln, axis=-1) - 1.0)))
        assert mean_err < 1e-10 and var_err < 1e-4, f"LayerNorm stats mismatch: mean_err={mean_err:.2e}, var_err={var_err:.2e}"

        # Constant token edge case (must not produce NaN!)
        y_const = user_mod.layer_norm(np.full((2, 16), 7.0), np.ones(16), np.zeros(16), eps=1e-5)
        assert np.all(np.isfinite(y_const)), "LayerNorm produced NaN on constant feature vector"

        # GELU checks: gelu(0)=0, gelu(-1)≈-0.1588, gelu(1)≈0.8412, gelu(3)≈2.996
        g_vals = user_mod.gelu(np.array([-1.0, 0.0, 1.0, 3.0]))
        assert abs(float(g_vals[1])) < 1e-12
        assert abs(float(g_vals[0]) - (-0.1588)) < 1e-3
        assert abs(float(g_vals[2]) - 0.8412) < 1e-3
        assert abs(float(g_vals[3]) - 2.9964) < 1e-3
        ln_gelu_ok = True
        tests.append(
            {
                "id": "layernorm_gelu",
                "name": "Ba (2016) LayerNorm 零方差容错与 GELU 激活精度校验",
                "passed": True,
                "message": f"LayerNorm 均值误差={mean_err:.1e}, 常量输入零 NaN; GELU(1)={float(g_vals[2]):.4f}.",
            }
        )
    except Exception as e:
        tests.append(
            {
                "id": "layernorm_gelu",
                "name": "Ba (2016) LayerNorm 零方差容错与 GELU 激活精度校验",
                "passed": False,
                "message": str(e),
            }
        )

    # Test 4: Complete Pre-LN & Post-LN Transformer Block + Permutation Equivariance
    block_ok = False
    if sdpa_ok and ln_gelu_ok:
        try:
            rng = np.random.default_rng(7)
            d_model, d_ff = 16, 64
            X_seq = rng.normal(0.0, 1.0, size=(8, d_model))
            bw = _make_block_weights(d_model, d_ff, rng)

            Y_pre, hw_pre = user_mod.transformer_block_forward(X_seq, bw, num_heads=4, causal=False, pre_ln=True)
            Y_post, _ = user_mod.transformer_block_forward(X_seq, bw, num_heads=4, causal=False, pre_ln=False)
            assert Y_pre.shape == (8, d_model) and hw_pre.shape == (4, 8, 8)
            assert Y_post.shape == (8, d_model)
            # Post-LN output must have unit variance per token (since gamma=1, beta=0)
            post_var_err = float(np.max(np.abs(np.var(Y_post, axis=-1) - 1.0)))
            assert post_var_err < 1e-3, f"Post-LN output variance should be ~1.0, got err={post_var_err:.2e}"

            # Permutation equivariance without PE
            perm = np.array([3, 0, 7, 2, 5, 1, 6, 4])
            Y_perm, _ = user_mod.transformer_block_forward(X_seq[perm], bw, num_heads=4, causal=False, pre_ln=True)
            equiv_err = float(np.max(np.abs(Y_perm - Y_pre[perm])))
            assert equiv_err < 1e-10, f"Transformer block without PE must be permutation equivariant (err={equiv_err:.2e})"
            block_ok = True
            tests.append(
                {
                    "id": "transformer_block",
                    "name": "完整 Pre-LN / Post-LN Transformer Block 与置换等变校验",
                    "passed": True,
                    "message": f"残差流与 GELU FFN 形态准确，无 PE 置换等变误差={equiv_err:.1e}.",
                }
            )
        except Exception as e:
            tests.append(
                {
                    "id": "transformer_block",
                    "name": "完整 Pre-LN / Post-LN Transformer Block 与置换等变校验",
                    "passed": False,
                    "message": str(e),
                }
            )
    else:
        tests.append(
            {
                "id": "transformer_block",
                "name": "完整 Pre-LN / Post-LN Transformer Block 与置换等变校验",
                "passed": False,
                "message": "Skipped due to earlier test failure.",
            }
        )

    # Test 5: Vaswani Footnote 4 Entropy Collapse + 8-Layer Pre-LN vs Post-LN Residual Stream Dynamics
    if pe_ok and block_ok:
        try:
            rng_v = np.random.default_rng(2017)
            dims = [4, 16, 32, 64, 128, 256]
            ent_scaled, ent_unscaled = [], []
            for dk in dims:
                Qv = rng_v.normal(0.0, 1.0, size=(12, dk))
                Kv = rng_v.normal(0.0, 1.0, size=(12, dk))
                Vv = rng_v.normal(0.0, 1.0, size=(12, dk))
                _, a_s = user_mod.scaled_dot_product_attention(Qv, Kv, Vv, scale=True)
                _, a_u = user_mod.scaled_dot_product_attention(Qv, Kv, Vv, scale=False)
                ent_scaled.append(round(_row_entropy(a_s), 3))
                ent_unscaled.append(round(_row_entropy(a_u), 3))
            assert ent_scaled[-1] > ent_unscaled[-1] + 1.0

            tests.append(
                {
                    "id": "scaling_proof",
                    "name": "Vaswani 脚注 4：1/√d_k 抑制 Softmax 熵坍缩实证",
                    "passed": True,
                    "message": f"d_k=256：开启缩放熵={ent_scaled[-1]:.2f} bits vs 关闭缩放坍缩至 {ent_unscaled[-1]:.2f} bits.",
                }
            )

            # Real NIST handwritten digit 8-row-patch sequence (seq_len=8, d_model=16)
            digit_idxs = np.where(ds.y == sample_digit)[0]
            digit_grid = ds.X[int(digit_idxs[0])].reshape(8, 8) / 16.0
            row_diffs = np.diff(digit_grid, axis=1, prepend=digit_grid[:, :1])
            X_patches = np.hstack([digit_grid, row_diffs])
            pe8 = user_mod.sinusoidal_positional_encoding(8, 16)
            X_in = X_patches + 0.35 * pe8

            # Pass through 8 stacked layers comparing Pre-LN vs Post-LN residual stream norms!
            rng_stack = np.random.default_rng(2020)
            layer_weights = [_make_block_weights(16, 64, rng_stack) for _ in range(8)]
            # Amplify Layer-1 Q/K slightly for crisp visual head specialization
            layer_weights[0]["W_Q"] *= 2.4
            layer_weights[0]["W_K"] *= 2.4

            h_pre = X_in.copy()
            h_post = X_in.copy()
            pre_rms = [round(float(np.sqrt(np.mean(h_pre ** 2))), 3)]
            post_rms = [round(float(np.sqrt(np.mean(h_post ** 2))), 3)]
            first_head_weights = None

            for idx_l, lw in enumerate(layer_weights):
                h_pre, hw = user_mod.transformer_block_forward(
                    h_pre, lw, num_heads=4, causal=causal, pre_ln=True, scale=scale
                )
                if idx_l == 0:
                    first_head_weights = hw
                h_post, _ = user_mod.transformer_block_forward(
                    h_post, lw, num_heads=4, causal=causal, pre_ln=False, scale=scale
                )
                pre_rms.append(round(float(np.sqrt(np.mean(h_pre ** 2))), 3))
                post_rms.append(round(float(np.sqrt(np.mean(h_post ** 2))), 3))

            assert first_head_weights is not None
            heads_payload = []
            for h in range(4):
                mat = first_head_weights[h]
                heads_payload.append(
                    {
                        "head": h + 1,
                        "entropy": round(_row_entropy(mat), 3),
                        "cells": [[col, row, round(float(mat[row, col]), 4)] for row in range(8) for col in range(8)],
                    }
                )

            pe_viz = user_mod.sinusoidal_positional_encoding(16, 24)
            pe_cells = [[c, r, round(float(pe_viz[r, c]), 3)] for r in range(16) for c in range(24)]

            metrics = {
                "d_k=256 缩放/无缩放熵": f"{ent_scaled[-1]:.2f} vs {ent_unscaled[-1]:.2f} bits",
                "8层 Pre-LN 残差流 RMS": f"{pre_rms[0]} → {pre_rms[-1]}",
                "8层 Post-LN 残差流 RMS": f"{post_rms[0]} → {post_rms[-1]}",
                "当前模式": "因果掩码 (Decoder)" if causal else "双向全连接 (Encoder)",
            }

            trace = {
                "kind": "self_attention_matrix",
                "causal": causal,
                "scale": scale,
                "sample_digit": sample_digit,
                "digit_grid": [[round(float(v * 16.0), 1) for v in row] for row in digit_grid],
                "row_labels": [f"Row {i}" for i in range(8)],
                "heads": heads_payload,
                "dims": dims,
                "ent_scaled": ent_scaled,
                "ent_unscaled": ent_unscaled,
                "depth_layers": [f"L{i}" for i in range(9)],
                "pre_ln_rms": pre_rms,
                "post_ln_rms": post_rms,
                "pe_rows": 16,
                "pe_cols": 24,
                "pe_cells": pe_cells,
            }
        except Exception as e:
            tests.append(
                {
                    "id": "scaling_proof",
                    "name": "Vaswani 脚注 4：1/√d_k 抑制 Softmax 熵坍缩实证",
                    "passed": False,
                    "message": str(e),
                }
            )
    else:
        tests.append(
            {
                "id": "scaling_proof",
                "name": "Vaswani 脚注 4：1/√d_k 抑制 Softmax 熵坍缩实证",
                "passed": False,
                "message": "Skipped due to earlier test failure.",
            }
        )

    return {"tests": tests, "metrics": metrics, "trace": trace}
