#!/bin/sh
# Production ASGI entrypoint. Runs the FastAPI app under uvicorn, reading the
# host/port/worker count from the ServerSettings env vars (with safe defaults),
# so docker-compose / an orchestrator can scale workers without a rebuild.
#
# NOTE on metrics + workers: prometheus_client keeps per-process counters, so
# running more than one worker without multiprocess mode means /metrics reflects
# a single worker. For a coherent cross-worker scrape either keep WORKERS=1 or
# set PROMETHEUS_MULTIPROC_DIR and run prometheus_client in multiprocess mode.
set -eu

exec uvicorn plagiarism_engine.web:app \
  --host "${PLAGENGINE_SERVER__HOST:-0.0.0.0}" \
  --port "${PLAGENGINE_SERVER__PORT:-8000}" \
  --workers "${PLAGENGINE_SERVER__WORKERS:-1}" \
  --proxy-headers \
  --forwarded-allow-ips "*"
