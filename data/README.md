# data/

Scaffold directory for datasets used to test and calibrate the plagiarism /
AI-text detection engine.

Intended contents:

- Raw source/suspicious document pairs for corpus-based testing (e.g. PAN
  plagiarism detection corpora).
- Processed/derived corpora used to exercise the Stage 1-6 pipeline beyond the
  small fixtures in `tests/fixtures/`.
- Labeled ground-truth sets used for calibration (see
  `stage4_semantic_search/calibration.py` and `stage6_ml_fusion/calibration.py`).

Not intended contents:

- Do not commit real or large datasets to this repository. Everything in this
  directory is gitignored by default (see `.gitignore`) other than this
  README. Use external storage (object storage, a data lake, DVC, etc.) and
  document retrieval instructions here as datasets are added.
