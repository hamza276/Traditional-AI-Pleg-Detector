# syntax=docker/dockerfile:1

# ---------------------------------------------------------------------------
# CPU build (active). GPU/CUDA variant is defined further below and inactive.
# ---------------------------------------------------------------------------

FROM python:3.11-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.11.8 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Install dependencies from the lockfile first so this layer only busts on
# uv.lock / pyproject.toml changes, not on every source edit.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev

COPY src/ ./src/
RUN uv sync --frozen --no-dev

FROM python:3.11-slim AS runtime

RUN useradd --create-home --uid 10001 appuser
WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/src /app/src
COPY docker/entrypoint.sh /app/docker/entrypoint.sh
RUN chmod +x /app/docker/entrypoint.sh

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PLAGENGINE_SERVER__HOST=0.0.0.0 \
    PLAGENGINE_SERVER__PORT=8000 \
    PLAGENGINE_SERVER__WORKERS=1

USER appuser

EXPOSE 8000

# Liveness/readiness against the existing health endpoint. start-period is
# generous because the first import warms the torch/transformers stack.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import os,urllib.request,sys; p=os.environ.get('PLAGENGINE_SERVER__PORT','8000'); sys.exit(0 if urllib.request.urlopen(f'http://127.0.0.1:{p}/api/v1/health', timeout=4).status==200 else 1)"

ENTRYPOINT ["/app/docker/entrypoint.sh"]

# ---------------------------------------------------------------------------
# GPU (CUDA) variant -- inactive scaffold for future GPU-accelerated stages.
# Left commented out; not part of the active build target.
# ---------------------------------------------------------------------------
#
# FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04 AS gpu-builder
#
# RUN apt-get update \
#     && apt-get install -y --no-install-recommends python3.11 python3.11-venv python3-pip \
#     && rm -rf /var/lib/apt/lists/*
#
# COPY --from=ghcr.io/astral-sh/uv:0.11.8 /uv /uvx /bin/
#
# ENV UV_COMPILE_BYTECODE=1 \
#     UV_LINK_MODE=copy \
#     UV_PYTHON_DOWNLOADS=never \
#     UV_PYTHON=python3.11
#
# WORKDIR /app
# COPY pyproject.toml uv.lock ./
# RUN uv sync --frozen --no-install-project --no-dev
# COPY src/ ./src/
# RUN uv sync --frozen --no-dev
#
# FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04 AS gpu-runtime
#
# RUN apt-get update \
#     && apt-get install -y --no-install-recommends python3.11 \
#     && rm -rf /var/lib/apt/lists/* \
#     && useradd --create-home --uid 10001 appuser
#
# WORKDIR /app
# COPY --from=gpu-builder /app/.venv /app/.venv
# COPY --from=gpu-builder /app/src /app/src
#
# ENV PATH="/app/.venv/bin:$PATH"
# USER appuser
#
# EXPOSE 8000
# CMD ["uvicorn", "plagiarism_engine.web:app", "--host", "0.0.0.0", "--port", "8000"]
