# CLAUDE.md

Context primer for Claude Code sessions in this repo (`plagiarism-engine`).

## Session start protocol

1. Read this file and `docs/REPO_MAP.md` **first**. Trust the map for
   module structure, public API, and the intra-package import graph
   instead of re-deriving them by reading every file.
2. Only deep-read the specific file(s) you are about to modify.
3. Run `python tools/repo_map.py --check` to confirm the map is current.
4. If your change adds/removes/renames a module, class, function, or
   internal import, run `python tools/repo_map.py` to regenerate
   `docs/REPO_MAP.json` / `docs/REPO_MAP.md` before committing — CI fails
   the build if the committed map is stale.

## Architecture

Six-stage plagiarism-detection pipeline (`src/plagiarism_engine/`), fused
into one verdict by Stage 6:

| Stage | Package | What it does | Status |
|---|---|---|---|
| 1 | `stage1_ingestion_retrieval` | Ingestion, chunking, winnowing fingerprints, MinHash LSH candidate retrieval | real, default |
| 2 | `stage2_candidate_verification` | RKR-GST exact-match tiling + IDF weighting over Stage 1 candidates | real, default |
| 3 | `stage3_local_alignment` | Smith-Waterman local alignment + syntactic tree similarity | real, default |
| 4 | `stage4_semantic_search` | Bi-encoder embeddings + ANN (HNSW/exact) semantic search, language-pair calibration | real, default |
| 5 | `stage5_stylometry` | Intrinsic stylometry / author-style anomaly detection | real, but only consumed by the `ai_text` stylometry bridge — **not imported by the plagiarism verdict path** (`orchestration/plagiarism_pipeline.py`) |
| 6 | `stage6_ml_fusion` | Feature aggregation + ruleset fusion -> calibrated verdict + explanation | real, default |

Additive tracks:
- **`ai_text/`** — "is this machine-generated" detection. Offline mock
  backends only; every weight is an **untrained heuristic placeholder**,
  not a calibrated model (see docstrings in `ai_text/heuristic_fusion.py`).
  Wired via `hybrid_pipeline.py` / CLI `--hybrid` / web `ai_text` field —
  opt-in, never affects the plagiarism verdict.
- **`batch/`** — fault-isolated batch runner (manifest -> worker pool ->
  checkpoint/resume -> summary) over the same Stage 1-4 pipeline. CLI:
  `plagiarism-engine batch`.
- **Redis storage** — `stage1_ingestion_retrieval/redis_storage_backend.py`,
  `stage4_semantic_search/redis_embedding_cache.py`. Selected via
  `settings.storage.retrieval_backend` / `embedding_cache_backend`;
  **in-memory is the default** — nothing changes unless explicitly set to
  `"redis"`.

Entry points: `cli.py` (single-doc CLI + `batch` subcommand), `web.py`
(FastAPI), `orchestration/plagiarism_pipeline.py` (the real Stage 1-4
composition), `hybrid_pipeline.py` (adds the opt-in ai-text head),
`pipeline_runner.py` (deterministic smoke/fallback path, `--smoke` /
`engine=deterministic`).

Config: everything tunable lives in `settings.py` (env-overridable via
`PLAGENGINE_<GROUP>__<FIELD>`). No hardcoded literals outside settings.

## Guardrails (hard rules)

- Tests/CI run fully **offline**: no network, GPU, real Redis, or model
  downloads. Use `fakeredis` for Redis tests; mock/in-memory backends are
  the offline default everywhere they exist.
- Tracked `.venv` is Python **3.11.9** — never rebuild it. For 3.12 checks,
  use an isolated scratch venv **outside the repo** via
  `UV_PROJECT_ENVIRONMENT`.
- Coverage gate (`.github/scripts/check_coverage.py` +
  `.github/coverage-baseline.json`) must pass. The baseline is a
  **ratchet** — raise it when coverage improves, never lower it just to
  make the gate pass.
- Don't modify an existing test's assertion unless strictly necessary —
  and call it out explicitly when you do.
- Composing/wiring new features (backends, batch, tooling) must not change
  Stage 1-4 detection **algorithms** or default single-doc CLI/web output.
- Every task ends with a clean tree (`git status --porcelain` empty) and
  logical, conventional commits.
- `docs/REPO_MAP.json` / `docs/REPO_MAP.md` must stay in sync with the
  code — CI runs `python tools/repo_map.py --check` and fails the build on
  drift.

Deferred (missing on purpose, not a bug): ai-text labeled-data sourcing,
real model training, and an evaluation harness.

## Refresh this map

`python tools/repo_map.py`
