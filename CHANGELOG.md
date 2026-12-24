# Changelog

All notable changes to **Machine Learning Dojo** are documented in this file.

## [1.1.0] — 2026-12-24

### Added
- **Bilingual UI Shell Toggle (`EN / 中`)**: Instant top-bar toggle switching navigation, difficulty filters, stage/unit headers (`stage_en` / `title_en`), code lab controls, visualization standby controls, and experiment log labels between Chinese and English while persisting to `localStorage`.
- **Extensibility Infrastructure**: Declarative `VISUALIZER_REGISTRY` plugin map, zero-dependency `scripts/new_unit.py` scaffolder for Unit 16+, generalized unit-count assertions, and AST-based `starter.py`/`reference.py` API signature-parity CI test.
- **Ecosystem & Academic Polish**: SVG `∂` favicon, English default `README.md` + `README.zh-CN.md`, `CITATION.cff` academic citation metadata, GitHub Issue/PR templates, `Yuze Li Hub` top-bar link, and zero-warning Node 24 (`@v7`/`@v5`) GitHub Actions workflows.

## [1.0.0] — 2026-12-24

### Added
- **6-Stage · 15-Unit Complete Progressive Curriculum** spanning Supervised Linear/Regularized/Generative Models, CART/RF/GBDT Ensembles, Kernel SVM, PCA/K-Means++, Reverse-Mode Autograd & MLP, Modern Optimizers (Momentum/RMSProp/Adam/Cosine), 2D CNN & Analytical Backprop, Full Pre-LN Transformer Block, GMM/EM & BIC, Probability Calibration (ECE/Temperature Scaling) & Shapley Attribution, and End-to-End Micro-GPT Language Model Training & Decoding.
- **Zero-AI-Fabrication Provenance Registry** (`registry/provenance.json`): 39 verified classic papers, open-access authoritative textbooks, and open-source visual guides, audited mechanically by `dojo.py verify-provenance` (including >= 2 open-access source gate per unit) and `dojo.py check-links`.
- **6 Unmodified Public Benchmark Datasets** (`datasets/MANIFEST.json` with SHA-256 verification): Efron Diabetes, UCI Breast Cancer (ID 17), UCI Wine (ID 109), UCI Red Wine Quality (ID 186, full 1,599 vectorized rows), UCI Handwritten Digits (ID 80), and Public-Domain Tiny Shakespeare (`1,115,394` chars).
- **Industrial Research Web Studio**: Real Dataset EDA (summary stats & Pearson correlation heatmap), CodeMirror 6 Python IDE, 15 Apache ECharts / SVG real-trace visualizers, Live Ablation Experiment Tracker with Markdown report export, Line-by-Line Code Diff Auditor, and Light/Dark themes.
- **Dual Execution Engines + CLI**: Subprocess-isolated timeout-guarded local Python/NumPy runner (`server/runner_server.py`), zero-install browser Pyodide WebAssembly Worker (`src/services/pyodideWorker.ts`), and Rustlings-style terminal CLI (`dojo.py`).
- **Mutation-Tested Verification Suite** (`tests/test_dojo_suite.py`): Provenance, EDA, all 15 reference/starter tests, 9 intentional-bug grader mutation tests, and infinite-loop timeout guard test.
