# Contributing to Machine Learning Dojo

Thank you for helping build an authentic, primary-source-grounded open-source machine learning education platform!

## Golden Rules for Every Pull Request

Please read [`CONTENT_POLICY.md`](CONTENT_POLICY.md) before contributing:

1. **Zero AI-Fabricated Theory**: Do not submit AI-written tutorial prose. Every new unit must point learners to verified classic papers (with DOI or arXiv ID) and author-published free textbooks or open-licensed visual essays.
2. **Real Public Datasets Only**: Every modeling dataset must be added to `datasets/fetch_datasets.py` with an authentic upstream URL, license, citation, and SHA-256 digest in `datasets/MANIFEST.json`.
3. **Real Computation Traces Only**: Every visualization must render numerical arrays emitted directly by executing the learner's Python/NumPy code inside `evaluator.py`.
4. **Full Verification Must Pass**: Before opening a PR, run:

```bash
python dojo.py verify-provenance
python dojo.py check-all
npm run build
```

## Adding a New Task Unit

1. Register any new primary papers/textbooks in `registry/provenance.json`.
2. If introducing a new public dataset, add it to `datasets/fetch_datasets.py`, run it to record its SHA-256 digest in `datasets/MANIFEST.json`, implement its loader in `dojo/dataset_loader.py`, and document its license in `THIRD_PARTY_LICENSES.md`.
3. Create `dojo/units/uXX_<slug>/` containing:
   - `unit.json` (metadata, verified `primary_readings`, cited `canonical_equations`, checkpoints, business scenario)
   - `starter.py` (clean student contract with docstrings & `NotImplementedError` stubs)
   - `reference.py` (pure NumPy reference solution)
   - `evaluator.py` (mathematical checks, real-dataset benchmarks, and computation trace emitter)
4. Add a matching real-trace visualizer component under `src/components/visualizers/` and wire it into `src/components/ComputationVisualizer.tsx`.
5. Run `npm run verify && npm run build`.
