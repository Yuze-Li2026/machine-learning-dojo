# Content Provenance & Zero-AI-Fabrication Policy

**Machine Learning Dojo** stands strictly on the shoulders of giants. Every piece of educational, mathematical, visual, and empirical material in this software follows four non-negotiable engineering invariants.

## 1. No AI-Fabricated Theory or Pseudo-Textbooks
- This repository **never** publishes AI-written textbook chapters, unverified derivations, or invented analogies.
- Every task unit's theory section is a **Primary Source Study Guide** consisting strictly of:
  1. Direct pointers to foundational peer-reviewed papers (verified via DOI or arXiv ID).
  2. Direct pointers to exact chapters and sections of freely accessible, author-published authoritative textbooks (Stanford CS229 Notes, ISLP, ESLII, *Mathematics for Machine Learning*, Bishop PRML, Goodfellow *Deep Learning*, *Dive into Deep Learning*).
  3. Open-source visual/annotated literature (Distill.pub, Harvard NLP *The Annotated Transformer*, Andrej Karpathy's `micrograd`, Jay Alammar's visual guides).
  4. Canonical equations rendered via open-source **KaTeX**, each tagged with its exact primary source citation.
  5. Verification reading checkpoints directing the learner back to the primary derivation.

## 2. No Synthetic or Fabricated Datasets
- Every modeling unit operates on **real, unmodified public benchmark datasets** fetched directly from canonical upstream repositories (UCI Machine Learning Repository, `scikit-learn`'s BSD-3-Clause bundled UCI/StatLib datasets, and the Public-Domain Tiny Shakespeare corpus curated via `karpathy/char-rnn`).
- All dataset files are tracked in `datasets/MANIFEST.json` with:
  - Exact upstream URL
  - Original creators, publication year, and DOI / UCI Repository ID
  - Upstream license
  - Exact cryptographic **SHA-256** digest verified automatically by `python dojo.py verify-provenance` and CI.

## 3. Real Internal Computation Visualizations Only
- Visualizations in Machine Learning Dojo **never** replay canned animations or hard-coded fake curves.
- Every chart, contour trajectory, regularization path, decision tree graph, residual waterfall, support vector corridor, eigen-digit matrix, autograd computation DAG, and multi-head attention heatmap is rendered via open-source libraries (**Apache ECharts**, **KaTeX**, SVG) directly from the live JSON computation trace emitted by executing the learner's Python/NumPy code on the real dataset.

## 4. Machine-Verifiable Provenance Gate
- Every `unit.json` must reference valid `source_ids` defined in `registry/provenance.json` (including at least two freely open-access primary sources) and a valid `dataset_id` defined in `datasets/MANIFEST.json` — all 15 curriculum units execute on verified public benchmark datasets.
- Contributions that introduce unverified links, missing citations, modified dataset rows, or fabricated educational claims will fail `python dojo.py verify-provenance` and cannot be merged.
