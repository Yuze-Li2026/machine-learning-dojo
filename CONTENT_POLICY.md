# Content Provenance & Zero-AI-Fabrication Policy

Machine Learning Dojo is a source-grounded learning tool, not a textbook or a record of the owner's study achievements. AI assistance may be used to organize study guides, implement software, and improve tests and documentation. Treat generated explanations as hypotheses until checked against the cited original source.

## 1. No AI-Fabricated Theory or Pseudo-Textbooks
- This repository should not publish invented sources, results, or unverified derivations as facts. The cited texts, rather than AI-written summaries, are the authoritative learning materials.
- Every task unit's theory section is a **Primary Source Study Guide** consisting strictly of:
  1. Direct pointers to foundational peer-reviewed papers (verified via DOI or arXiv ID).
  2. Direct pointers to exact chapters and sections of freely accessible, author-published authoritative textbooks (Stanford CS229 Notes, ISLP, ESLII, *Mathematics for Machine Learning*, Bishop PRML, Goodfellow *Deep Learning*, *Dive into Deep Learning*).
  3. Open-source visual/annotated literature (Distill.pub, Harvard NLP *The Annotated Transformer*, Andrej Karpathy's `micrograd`, Jay Alammar's visual guides).
  4. Canonical equations rendered via open-source **KaTeX**, each tagged with its exact primary source citation.
  5. Verification reading checkpoints directing the learner back to the primary derivation.

## 2. Real benchmark data and declared transformations
- Modeling units use **real public benchmark data** from exact registered upstream files (UCI Machine Learning Repository, `scikit-learn`'s BSD-3-Clause bundled UCI/StatLib datasets, and the Public-Domain Tiny Shakespeare corpus curated via `karpathy/char-rnn`).
- All dataset files are tracked in `datasets/MANIFEST.json` with:
  - Exact upstream URL
  - Original creators, publication year, and DOI / UCI Repository ID
  - Upstream license
  - Exact cryptographic **SHA-256** digest verified automatically by `python dojo.py verify-provenance` and CI.

Packaged files may already be subsets (for example, scikit-learn Digits). Loaders may recode targets, window text, split or subset data. Document these transformations and the actual evaluated split rather than claiming to train on the complete upstream dataset. Synthetic numerical test inputs used for correctness checks, if any, are not benchmark observations. Clinical examples are educational only.

## 3. Real Internal Computation Visualizations Only
- Visualizations in Machine Learning Dojo **never** replay canned animations or hard-coded fake curves.
- Every chart, contour trajectory, regularization path, decision tree graph, residual waterfall, support vector corridor, eigen-digit matrix, autograd computation DAG, and multi-head attention heatmap is rendered via open-source libraries (**Apache ECharts**, **KaTeX**, SVG) directly from the live JSON computation trace emitted by executing the learner's Python/NumPy code on the real dataset.

## 4. Machine-Verifiable Provenance Gate
- Every `unit.json` must reference valid `source_ids` defined in `registry/provenance.json` (including at least two freely open-access primary sources) and a valid `dataset_id` defined in `datasets/MANIFEST.json` — all 15 curriculum units execute on verified public benchmark datasets.
- `python dojo.py verify-provenance` verifies local file hashes, required metadata and references between registry entries and units. It does not prove a linked source exists, substantiate a mathematical claim, or independently establish upstream authenticity. `python dojo.py check-links` separately probes URLs. Human review of original sources and upstream license terms is still required for substantive changes. An accessible link is not permission to redistribute a work. Tests establish behavior for their specified cases, not that the learner has mastered the topic.

## Third-party rights

The root MIT license covers original repository software, not all referenced or included third-party content. Dataset-specific attribution, upstream terms and licenses are listed in `datasets/MANIFEST.json` and `THIRD_PARTY_LICENSES.md`. Free-to-read material is not automatically free to copy or redistribute. Review the actual applicable terms before adding copied or modified third-party assets; do not infer broad reuse permission from this registry alone.
