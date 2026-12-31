# Machine Learning Dojo

> **Standing on the shoulders of giants.**  
> **English** · [简体中文](README.zh-CN.md) · [Live Zero-Install Workbench (GitHub Pages)](https://yuze-li2026.github.io/machine-learning-dojo/)

An interactive, primary-source-grounded Machine Learning workbench for learners who have basic math and Python foundations and want to understand how core ML and LLM algorithms actually work from first principles.

Every task unit pairs **references to classic papers and open-access textbooks** with **public benchmark datasets with recorded upstream files**, **pure-NumPy from-scratch implementations**, **strict numerical verification**, and **live internal computation visualizations**.

[![Live Workbench](https://img.shields.io/badge/Live%20Workbench-GitHub%20Pages%20(Pyodide)-0f766e.svg)](https://yuze-li2026.github.io/machine-learning-dojo/)
[![CI](https://github.com/Yuze-Li2026/machine-learning-dojo/actions/workflows/ci.yml/badge.svg)](https://github.com/Yuze-Li2026/machine-learning-dojo/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Yuze-Li2026/machine-learning-dojo?color=9a3412)](https://github.com/Yuze-Li2026/machine-learning-dojo/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-1b3b6f.svg)](LICENSE)
[![Provenance Policy](https://img.shields.io/badge/Provenance-Zero%20AI%20Fabrication-0f766e.svg)](CONTENT_POLICY.md)
[![Curriculum: 15 Units](https://img.shields.io/badge/Curriculum-6%20Stages%20%C2%B7%2015%20Units-9a3412.svg)](#curriculum-6-stages--15-progressive-units)

<p align="center">
  <img src="docs/images/curriculum-architecture.svg" alt="Machine Learning Dojo 6-Stage 15-Unit Architecture" width="100%" />
</p>

## Real Internal Computation Traces

All four panels below are plotted directly from live numerical traces emitted by executing the pure-NumPy reference implementations on the verified public datasets (Efron Diabetes, UCI/NIST Digits, and Tiny Shakespeare):

<p align="center">
  <img src="docs/images/real-traces-gallery.svg" alt="Real Computation Traces from Pure-NumPy Reference Runs" width="100%" />
</p>

---

## Who Is This For?

- Students and engineers who know basic linear algebra, calculus, probability, and Python, and want a structured path from **Linear Regression** all the way to **Transformers and Micro-GPT** without black-box frameworks.
- Self-learners studying **Stanford CS229**, **ISLP / ESLII**, **Bishop PRML**, **Goodfellow Deep Learning**, or **Andrej Karpathy's `micrograd` / `nanoGPT`** who want hands-on, auto-graded exercises tied directly to chapter anchors.
- Instructors looking for a zero-install browser lab (via **Pyodide WebAssembly**) or local Python/NumPy grading harness with mutation-tested checks.

---

## Core Engineering Principles

1. **Primary-Source Provenance (`registry/provenance.json`)**: 39 registered peer-reviewed papers, open-access textbooks, and reference implementations; checked structurally by `python dojo.py verify-provenance` (requiring at least 2 declared open-access source references per unit). `python dojo.py check-links` probes links separately; neither command establishes mathematical accuracy or upstream authenticity.
2. **Unmodified Public Datasets (`datasets/MANIFEST.json`)**: 6 benchmark sources (7 upstream-format files, local SHA-256 checks): Efron Diabetes, UCI Breast Cancer (ID 17), UCI Wine (ID 109), UCI Red Wine Quality (ID 186), scikit-learn packaged Handwritten Digits subset (UCI ID 80), and Public-Domain Tiny Shakespeare.
3. **Real Computation Visualizations**: 15 interactive **Apache ECharts**, **KaTeX**, and **SVG DAG** visualizers rendered directly from numerical traces emitted by the learner's Python/NumPy code (loss contours, Efron regularization paths, CART topologies, autograd DAGs, CNN feature maps, multi-head attention, reliability diagrams, Shapley values, and Micro-GPT decoding).
4. **Dual Execution Modes + CLI**:
   - **Zero-Install Browser Mode**: Open https://yuze-li2026.github.io/machine-learning-dojo/ — runs Python/NumPy in-browser via Pyodide WebAssembly.
   - **Trusted-local Workbench (`npm run dev`)**: Subprocess runner with 25-second timeout protection; not an operating-system security sandbox.
   - **Rustlings-Style Terminal CLI (`dojo.py`)** + mutation-resistant test suite (`tests/test_dojo_suite.py`).

---

## Curriculum (6 Stages · 15 Progressive Units)

| # | Stage | Unit | Real Dataset | Primary Sources | Live Computation Visualization |
|---|---|---|---|---|---|
| 01 | Stage I | **Linear Regression, Conditioning & Gradient Descent** | Efron Diabetes (`n=442`) | CS229 §1, ISLP Ch.3, MML §9.2, Goh (2017) | 2D MSE loss contour + GD trajectory + condition number |
| 02 | Stage I | **Regularization & Coordinate Descent (Ridge & Lasso)** | Efron Diabetes (`n=442`) | Hoerl & Kennard (1970), Tibshirani (1996), Efron (2004), ESL §3.4 | Efron Fig. 1 coefficient path + 5-fold CV curve |
| 03 | Stage I | **Logistic Regression, MLE & Clinical Risk Thresholds** | UCI Breast Cancer (`n=569`) | Cox (1958), CS229 §2.1, ISLP §4.3, PRML §4.3 | 2D probability surface + ROC + interactive FN/FP matrix |
| 04 | Stage I | **Generative Models: Gaussian Naive Bayes & Fisher LDA** | UCI Wine (`n=178`) | Fisher (1936), CS229 §4–5, ISLP §4.4, PRML §4.2 | Linear LDA vs quadratic NB boundary + shrinkage NLL + 13×13 Σ |
| 05 | Stage II | **CART Decision Trees & Impurity Splitting** | UCI Wine (`n=178`) | Breiman et al. (1984), ISLP §8.1, ESL §9.2 | Recursive CART tree graph + axis-aligned partitions |
| 06 | Stage II | **Random Forests (Bagging) & Gradient Boosted Trees (GBDT)** | UCI Red Wine Quality (`n=1,599`) | Breiman (2001), Friedman (2001), ESL Ch.10 & 15 | Stagewise RF vs GBDT RMSE + residual decay + feature gain |
| 07 | Stage II | **Support Vector Machines (SVM) & The Kernel Trick** | UCI Breast Cancer (`n=569`) | Cortes & Vapnik (1995), CS229 §6, PRML §7.1, ESL §12 | RBF decision boundary + support vectors + 36×36 Gram matrix |
| 08 | Stage III | **PCA Spectral Decomposition & K-Means++ Clustering** | UCI/NIST Digits (`n=1,797`) | Pearson (1901), Lloyd (1982), MML Ch.10, CS229 §11/13 | 8×8 eigen-digits + low-rank reconstructions + centroid paths |
| 09 | Stage IV | **Reverse-Mode Autograd Engine & 2-Layer MLP** | UCI/NIST Digits (`n=1,797`) | Rumelhart et al. (1986), Karpathy `micrograd`, Goodfellow §6.5 | Live Autograd SVG DAG (`val`/`grad`) + 8×8 hidden filters |
| 10 | Stage IV | **Modern Optimizers: Momentum, RMSProp, Adam & Cosine LR** | Efron Diabetes + UCI Digits | Polyak (1964), Kingma & Ba (2015), SGDR (2017), Goh (2017) | Ill-conditioned ravine optimizer race + MLP convergence + SGDR |
| 11 | Stage IV | **2D Convolution, MaxPool2D & Analytical CNN Backprop** | UCI/NIST Digits (`8×8`) | LeCun et al. (1998), Goodfellow Ch.9, d2l.ai Ch.7 | Learned 3×3 kernels + 6×6 ReLU maps + 3×3 MaxPool maps |
| 12 | Stage V | **Complete Transformer Block (MHA + Pre-LN + GELU)** | UCI/NIST Digits (`8×8` rows) | Vaswani (2017), Ba (2016), Hendrycks (2016), Xiong (2020) | 4-head attention + 1/√d_k entropy collapse + 8-layer Pre/Post-LN |
| 13 | Stage VI | **Gaussian Mixture Models (GMM), EM Algorithm & BIC** | UCI Wine (`n=178`) | Dempster-Laird-Rubin (1977), CS229 §12, PRML Ch.9, MML Ch.11 | Strict EM log-likelihood ascent + soft uncertainty + BIC curve |
| 14 | Stage VI | **Temperature Scaling Calibration, ECE & Shapley Attribution** | UCI Breast Cancer (`n=569`) | Guo et al. (ICML 2017), Lundberg & Lee (SHAP 2017), Breiman (2001) | Reliability diagram + NLL(T) convexity + local Shapley waterfall |
| 15 | Stage VI | **Capstone: End-to-End Micro-GPT Training & Top-k Decoding** | Tiny Shakespeare (`1.11M chars`) | Bengio (2003), Radford (GPT-2 2019), Karpathy `nanoGPT` | Perplexity curve + causal attention heatmap + live generation |

---

## Start studying

See [learning guide / 学习指南](docs/LEARNING_GUIDE.md) for prerequisites, suggested sequence, hands-on objectives and evidence to record. The repository's reference outputs and test passes are software verification, not personal achievements. AI assistance may contribute to the tool and its documentation; original papers, books and your own experimental observations are the authoritative learning material.

## Data scope

The manifest identifies the exact downloaded files. The scikit-learn packaged Digits data contains 1,797 examples, not the complete UCI training and test sets. The breast-cancer loader flips class encoding so malignant is positive; the Shakespeare loader exposes up to 40,000 16-token windows plus the text. Model units may split or subset loaded data. These are educational datasets and models, not clinical decision tools. See [learning guide](docs/LEARNING_GUIDE.md) for recording the actual data scope of each run.

## Quick Start

### Option 1: Try Online (Zero Install)
Open **https://yuze-li2026.github.io/machine-learning-dojo/** directly in your browser.

### Option 2: Run Locally (Fast Native Python/NumPy)

CI's baseline is **Python 3.11** (`numpy` only) and **Node.js 22**. Other versions may work but are not covered by the full CI matrix:

```bash
python -m pip install -r requirements.txt
npm ci
npm run dev
```

Open `http://localhost:5173`. Run only code that you trust: native mode and the CLI execute code with your current user's permissions. Do not expose the native server to other machines or use it to run untrusted submissions. The browser workbench does not need the native server. Use the static Pages deployment when you want browser-only execution without access to the local native API. Browser execution is not a general-purpose security sandbox: code can access WebAssembly/browser capabilities in its Worker. Use only trusted code in local development, including the browser-runtime option. Native HTTP accepts only the session-authenticated proxy and limits concurrent evaluation to two runs. You can also double-click `start-dojo.bat` (Windows) or run `./start-dojo.sh` (macOS/Linux).

### Option 3: Terminal CLI & Verification Suite

```bash
python dojo.py list
python dojo.py info 01
python dojo.py init 01
python dojo.py test 01
python dojo.py check-links
npm run verify
```

---

## Related Open-Source CS & AI Study Projects

Part of a cohesive, open-source Computer Science & AI self-study roadmap:

| Stage | Repository | Topic & Format |
|---|---|---|
| Math Foundation | [discrete-mathematics](https://github.com/Yuze-Li2026/discrete-mathematics) ([Reader](https://yuze-li2026.github.io/discrete-mathematics/)) | MIT 6.042J (Fall 2010) 25-lecture Chinese notes, cheatsheet, Python verifiers & online KaTeX reader |
| Math Foundation | [linear-algebra-map](https://github.com/Yuze-Li2026/linear-algebra-map) ([DAG](https://yuze-li2026.github.io/linear-algebra-map/)) | MIT 18.06 (Gilbert Strang) 30-concept Obsidian vault & interactive prerequisite DAG |
| Algorithms & DS | [algorithm-atlas](https://github.com/Yuze-Li2026/algorithm-atlas) ([Web App](https://yuze-li2026.github.io/algorithm-atlas/)) | Interactive algorithm atlas (12 branches, 135 topics, spaced repetition, Web/Android/Windows) |
| Statistical ML | [stat-learning-numpy](https://github.com/Yuze-Li2026/stat-learning-numpy) ([Atlas](https://yuze-li2026.github.io/stat-learning-numpy/)) | Pure-NumPy from-scratch implementations of Li Hang's *Statistical Learning Method* (19 chapters, 59 plots) |
| Modern ML & LLM | **machine-learning-dojo** ([Studio](https://yuze-li2026.github.io/machine-learning-dojo/)) | 15 interactive pure-NumPy ML & Transformer/Micro-GPT units with live computation visualizations |

---

## License & Attribution

- Original code is released under the [MIT License](LICENSE).
- All benchmark datasets, academic papers, open-access textbooks, and OSS libraries are attributed in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) and [registry/provenance.json](registry/provenance.json).
