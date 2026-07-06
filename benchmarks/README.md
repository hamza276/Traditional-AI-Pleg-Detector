# benchmarks/

Scaffold directory for performance and accuracy benchmarking of the detection
pipeline.

Intended contents:

- Benchmark scripts/harnesses that run
  `pipeline_runner.run_deterministic_pipeline` against labeled corpora and
  report precision/recall/F1.
- Latency/throughput benchmarks for individual stages (ingestion, retrieval,
  alignment, semantic search, stylometry, ML fusion).
- Small benchmark result summaries for tracking detector quality over time.

Not intended contents:

- Large raw benchmark outputs (result dumps, generated reports, profiler
  traces) are gitignored by default (see `.gitignore`); commit only benchmark
  code and small summary artifacts.
