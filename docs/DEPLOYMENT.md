# Deployment

Production-hardening guide for the plagiarism engine: how to run the container
stack, turn on authentication/rate limiting/CORS, point the app at Redis, scale
workers, and read the observability signals.

Everything here is **opt-in**. With a default `.env` the service behaves exactly
as the single-container app always did — auth open, rate limiting off, CORS off,
tracing off — plus structured logs and a `/metrics` endpoint.

## 1. Quick start (full stack)

```bash
cp .env.example .env          # then edit secrets/toggles
docker compose up --build
```

This starts four services:

| Service      | Port  | Purpose                                                        |
|--------------|-------|----------------------------------------------------------------|
| `app`        | 8000  | FastAPI API (uvicorn). Health at `/api/v1/health`, scan at `/api/v1/scan`, metrics at `/metrics`. |
| `redis`      | —     | Retrieval index, embedding cache, and (optional) rate-limit store. |
| `prometheus` | 9090  | Scrapes `app:8000/metrics` every 15s.                          |
| `grafana`    | 3000  | Pre-provisioned Prometheus datasource + the **Plagiarism Engine** dashboard. |

Grafana logs in with `GRAFANA_ADMIN_USER` / `GRAFANA_ADMIN_PASSWORD` from `.env`.

Run just the API container (no monitoring):

```bash
docker build -t plagiarism-engine:latest .
docker run --rm -p 8000:8000 --env-file .env plagiarism-engine:latest
curl -fsS http://localhost:8000/api/v1/health
curl -fsS http://localhost:8000/metrics | head
```

The image runs as a non-root user (`appuser`, uid 10001), starts uvicorn via
`docker/entrypoint.sh`, and ships a `HEALTHCHECK` that probes
`/api/v1/health` (a 60s start period covers the first torch/transformers import).

## 2. Enabling authentication

Auth supports **API keys and JWTs simultaneously** — when enabled, a request is
accepted if it satisfies *either* active scheme. Default is **disabled (open)**.

```dotenv
PLAGENGINE_SECURITY__AUTH_ENABLED=true
PLAGENGINE_SECURITY__AUTH_SCHEMES=api_key,jwt      # or just one
PLAGENGINE_SECURITY__API_KEYS=key-one,key-two       # comma-separated
PLAGENGINE_SECURITY__JWT_SECRET=<32+ byte random>
PLAGENGINE_SECURITY__JWT_ALGORITHM=HS256
```

Call it:

```bash
# API key
curl -H "X-API-Key: key-one" -X POST http://localhost:8000/api/v1/scan -d '{...}'

# JWT (HS256 signed with JWT_SECRET; standard exp/aud/iss claims verified)
curl -H "Authorization: Bearer <token>" -X POST http://localhost:8000/api/v1/scan -d '{...}'
```

Unauthenticated requests get `401` with a `WWW-Authenticate` header. `/api/v1/health`
stays open (for container/orchestrator probes). To also gate `/metrics` behind
auth, set `PLAGENGINE_OBSERVABILITY__METRICS_REQUIRE_AUTH=true`.

## 3. Rate limiting

Fixed-window limiter, keyed by API key when present else client IP. Default off.

```dotenv
PLAGENGINE_SECURITY__RATE_LIMIT_ENABLED=true
PLAGENGINE_SECURITY__RATE_LIMIT_REQUESTS=60
PLAGENGINE_SECURITY__RATE_LIMIT_WINDOW_SECONDS=60
PLAGENGINE_SECURITY__RATE_LIMIT_BACKEND=redis        # "memory" (per-worker) | "redis" (shared)
```

Over-limit requests get `429` with `Retry-After`. Use `redis` when running more
than one worker/replica so the limit is shared; `memory` is per-process.

## 4. CORS and security headers

CORS is off by default. When enabled it uses an **explicit origin allow-list**
(never `*` together with credentials — that combination is dropped):

```dotenv
PLAGENGINE_SECURITY__CORS_ENABLED=true
PLAGENGINE_SECURITY__CORS_ALLOW_ORIGINS=https://app.example.com,https://admin.example.com
PLAGENGINE_SECURITY__CORS_ALLOW_CREDENTIALS=false
```

Security response headers (`X-Content-Type-Options`, `X-Frame-Options`,
`Referrer-Policy`) are on by default. Enable HSTS once behind TLS:

```dotenv
PLAGENGINE_SECURITY__HSTS_ENABLED=true
```

The existing request-size cap and error obfuscation (no stack traces or input
text ever leak) remain in force underneath the new middleware stack.

## 5. Pointing at Redis

`docker-compose.yml` already sets `PLAGENGINE_STORAGE__REDIS_URL=redis://redis:6379/0`
for the `app` service. To use Redis for retrieval + embedding cache + rate limit:

```dotenv
PLAGENGINE_STORAGE__RETRIEVAL_BACKEND=redis
PLAGENGINE_STORAGE__EMBEDDING_CACHE_BACKEND=redis
PLAGENGINE_SECURITY__RATE_LIMIT_BACKEND=redis
PLAGENGINE_STORAGE__REDIS_URL=redis://redis:6379/0
```

The in-memory backends remain the default when these are unset.

## 6. Scaling workers (and the metrics caveat)

```dotenv
PLAGENGINE_SERVER__WORKERS=4
```

`prometheus_client` keeps **per-process** counters. With more than one worker and
no multiprocess mode, a `/metrics` scrape reflects a single worker. For a coherent
cross-worker view either keep `WORKERS=1` (and scale via replicas behind a load
balancer, letting Prometheus aggregate) or configure `PROMETHEUS_MULTIPROC_DIR`
with prometheus_client's multiprocess collector. Latency/verdict/cache/error
counters are otherwise fully additive across replicas at the Prometheus layer.

## 7. Observability signals

- **Logs** — JSON to stdout/stderr, one object per line, each carrying a
  `correlation_id`. Inbound `X-Correlation-ID` is honored and echoed on the
  response; the pipeline and batch runner thread it through their logs (batch
  derives a per-document id `{batch_id}:{entry_id}`). Logs never contain
  suspicious/source text.
- **Metrics** (`/metrics`): `plagengine_http_requests_total`,
  `plagengine_http_request_duration_seconds`,
  `plagengine_pipeline_stage_duration_seconds`, `plagengine_verdicts_total`,
  `plagengine_batch_documents_total`, `plagengine_batch_documents_per_second`,
  `plagengine_embedding_cache_lookups_total`, `plagengine_errors_total`, plus the
  default `process_*`/`python_*` collectors.
- **Tracing** (optional): off by default. Install the extra and enable it:
  ```bash
  pip install 'plagiarism-engine[otel]'
  ```
  ```dotenv
  PLAGENGINE_OBSERVABILITY__TRACING_ENABLED=true
  PLAGENGINE_OBSERVABILITY__TRACING_EXPORTER=otlp
  PLAGENGINE_OBSERVABILITY__TRACING_OTLP_ENDPOINT=http://otel-collector:4318/v1/traces
  ```
  Without the extra (or with `TRACING_ENABLED=false`) tracing is a pure no-op, so
  CI and default installs never need a collector.

## 8. CI image smoke test

CI builds the runtime image and smoke-tests just the **app container** (not the
full compose stack — Redis/Prometheus/Grafana are heavy and not needed to prove
the API boots): it starts the container, waits for health, and asserts
`/api/v1/health` and `/metrics` both return `200`. The full stack is intended for
local/staging use via `docker compose up`.
