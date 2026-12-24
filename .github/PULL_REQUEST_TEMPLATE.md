## Summary
<!-- Describe what this PR adds or fixes -->

## Zero-AI-Fabrication & Provenance Checklist (Mandatory)
- [ ] No AI-fabricated textbook prose, invented citations, or synthetic toy datasets were added (`CONTENT_POLICY.md`).
- [ ] Every new paper/textbook/tool is registered in `registry/provenance.json` with verified official URL, DOI/arXiv ID, and license.
- [ ] Every task unit cites **>= 2 freely open-access** primary authoritative sources.
- [ ] Any new public dataset is fetched unmodified via `datasets/fetch_datasets.py` with SHA-256 checksum recorded in `datasets/MANIFEST.json` and license documented in `THIRD_PARTY_LICENSES.md`.
- [ ] Every visualization renders strictly from live numerical trace arrays emitted by executing the learner's Python/NumPy code.

## Automated Verification
- [ ] `python dojo.py verify-provenance` passes with 0 errors.
- [ ] `python dojo.py check-all` passes across all units.
- [ ] `python -m unittest discover -s tests -v` passes (including grader mutation tests).
- [ ] `npm run build` succeeds with 0 TypeScript or Vite errors.
