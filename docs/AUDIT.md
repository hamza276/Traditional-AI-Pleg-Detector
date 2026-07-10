# Audit backlog

Confirmed bugs found by a full-codebase audit of the detection pipeline,
orchestration, and the production-hardening layers (security / web /
observability / batch). We fix these **one at a time**, each with a
regression test, then move on to the deferred data + training + eval phases.

Convention: one row per finding. `Status` is `open`, `fixed (<commit>)`, or
`wontfix (<reason>)`. Severity is the audit's assessment. Ranked most-severe
first. Do not delete fixed rows — they document what changed and why.

## Open / fixed

### SEC-1 — Rate-limit bypass via attacker-controlled `X-API-Key` header — **HIGH** — fixed (this commit)
`security/rate_limit.py` `_client_key` bucketed requests by the raw,
*unvalidated* `X-API-Key` header. An anonymous caller could rotate a fresh
random key on every request, minting a new fixed-window bucket each time and
never being throttled — defeating the limiter's entire purpose (DoS/abuse
protection), even with `rate_limit_enabled=True`.
**Fix:** only trust a presented key as the bucket id when it is a *configured*
key (`security.api_keys`); unrecognised/absent keys fall back to the peer-IP
bucket. Regression tests: `test_dependency_ignores_unconfigured_api_key_and_limits_per_ip`,
`test_dependency_configured_key_gets_own_budget_apart_from_ip`. Existing
`test_dependency_limits_per_api_key` was renamed + updated (it encoded the
buggy header-trust behavior) — called out in the fix commit.

### ORCH-1 — Paraphrase-fallback Stage 4 can attribute plagiarism to a prior *suspicious* doc — **MED-HIGH** — open
`orchestration/plagiarism_pipeline.py` `_best_stage4_result` (~L518-522) builds
its fallback candidate set from `corpus.document_ids()`, which includes every
*ingested* document — including previously-checked **suspicious** inputs, which
`ingest_document` stores but never adds to the retrieval index/source set. In
the designed "index once, check many" reuse pattern, the fallback semantic scan
can select a prior suspicious doc as the best match, so `source_document_id`
points at a document that was never part of the reference corpus.
**Note:** changes verdict/attribution behavior → requires golden-value tests and
an explicit flag when fixed. Fix: restrict the fallback set to actually-indexed
source ids (mirror the source-id tracking used by `_source_document_count`).

### S4-1 — Raw-similarity prefetch drops the strongest *calibrated* cross-lingual match — **MED-HIGH** — open
`stage4_semantic_search/orchestrator.py` (~L277-286) prefetches neighbors ranked
by **raw** cosine similarity, then calibration re-ranks/thresholds by
**calibrated** similarity. Because each source segment's language pair can carry
a different scale/bias, a match that would win after calibration can be excluded
from the raw prefetch entirely and never scored. Defeats the cross-lingual
purpose whenever `len(source_segments) > raw_top_k` and language scales differ.
**Note:** recall/verdict-affecting → golden tests + flag when fixed.

### SEC-2 — Unbounded metric label cardinality from unmatched routes — **MED** — fixed (this commit)
`web.py` `_route_label` (~L283-287) falls back to the raw request path for
requests that match no route (404s), so an attacker GETting thousands of unique
non-existent paths mints unbounded `route` label series on the HTTP counter +
histogram → Prometheus registry memory growth. **Fix:** return the fixed
sentinel `"<unmatched>"` when `scope["route"]` is unset; matched-route labels are
unchanged, so every unmatched request collapses onto a single bounded series.
Regression tests (`tests/test_web_helpers.py`):
`test_route_label_unmatched_route_uses_sentinel_not_raw_path`,
`test_route_label_distinct_unmatched_paths_collapse_to_one_series`,
`test_route_label_matched_route_uses_templated_path`. No existing assertion
changed; no detection algorithm or default value affected.

### SEC-3 — JWT `exp` claim not required; non-expiring tokens accepted forever — **MED** — fixed (this commit)
`security/auth.py` `verify_jwt_token` (~L92-107) called `jwt.decode` without
`options={"require": ["exp"]}`. PyJWT only checks `exp` when present, so a token
minted without `exp` authenticated indefinitely. **Fix:** `verify_jwt_token`
now passes `options={"require": [...]}` (with `verify_exp` left on) so every
accepted token must carry the required claims. The required-claims set is
settings-driven via the new `security.jwt_required_claims` (comma/whitespace
list, default `"exp"`) — only `exp` is required by default; `iat`/`nbf` were
not added so existing valid-token tests (which omit them) still pass. A validly
signed token lacking `exp` now hits the same generic 401 path as any other
invalid token. Regression tests (`tests/test_security_auth.py`):
`test_enabled_rejects_jwt_without_exp`, `test_verify_jwt_rejects_token_without_exp`,
`test_verify_jwt_accepts_token_with_future_exp`,
`test_verify_jwt_required_claims_overridable`. No existing assertion changed; no
detection algorithm or default verdict value affected.

### S6-2 — `_reduce_feature_values` reduces mean-named features by MAX — **MED** — open
`stage6_ml_fusion/verdict_generator.py` `_reduce_feature_values` (~L359-384)
matches substrings `similarity/coverage/confidence/ratio/score` → `max()` before
the mean fallback, so `stage3_mean_alignment_similarity`,
`stage4_mean_topk_calibrated_similarity`, `stage5_mean_anomaly_score` are
max-reduced when multiple same-stage results are aggregated. Masked by the
internal pipeline (one result per stage), but wrong for direct multi-result
`VerdictGenerator` callers. **Note:** verdict-affecting → golden tests + flag.

## Low severity (tracked, batchable)

- **SEC-4** — API-key membership isn't constant-time (`auth.py:151-154`); use `hmac.compare_digest`. — fixed (this commit): `build_auth_dependency` now validates a presented key via the new `_api_key_matches` helper, which compares it against each configured key with `hmac.compare_digest` over UTF-8 bytes and does not short-circuit on the first match — so response time no longer leaks key material. Same keys accepted/rejected, same generic 401 path. Regression tests (`tests/test_security_auth.py`): `test_sec4_configured_api_key_still_accepted`, `test_sec4_wrong_api_key_still_rejected`, `test_sec4_empty_api_key_still_rejected`, `test_sec4_missing_api_key_still_rejected`, `test_sec4_api_key_matches_helper_accepts_only_configured_keys`, `test_sec4_api_key_matches_non_ascii_rejects_without_raising`, `test_sec4_api_key_matches_empty_keyset_never_matches`. No existing assertion changed; no detection algorithm or default value affected.
- **SEC-5** — 500 responses lose the correlation id (`web.py`): the observability middleware exits its `bind_correlation_id` block before the outer error handler runs, so `X-Correlation-ID` is `None` on unhandled 500s. — fixed (this commit): the observability middleware now stashes the resolved correlation id on `request.state.correlation_id` (shared scope state) while the context is still active, and the unhandled-exception (500) handler recovers it via the new `_correlation_id_from_request` helper — which Starlette's outer `ServerErrorMiddleware` invokes after the context has unwound (where `get_correlation_id()` is `None`). `_error_response` gained an optional `correlation_id` override the 500 handler passes explicitly; the 413/422/4xx handlers still run inside the active context and rely on the unchanged `get_correlation_id()` fallback. Incoming-header-else-generated precedence is preserved, and the 500 body stays the generic `{"detail": "Internal server error."}` — no input text or stack trace leaks. Success-path behavior is unchanged. Regression tests: `tests/test_web_hardening.py` (`test_unhandled_500_generates_correlation_header`, `test_unhandled_500_echoes_incoming_correlation_header`, `test_unhandled_500_stays_leak_safe_with_correlation_header`, `test_success_response_still_carries_correlation_header`) plus deterministic sync-helper tests in `tests/test_web_helpers.py` (`test_correlation_id_from_request_prefers_request_state`, `test_correlation_id_from_request_falls_back_to_context`, `test_error_response_uses_explicit_correlation_id_without_active_context`, `test_unhandled_exception_handler_echoes_state_correlation_id`). No existing assertion changed; no detection algorithm or default verdict value affected.
- **SEC-6** — `configure_logging(force=True)` in text mode stacks duplicate handlers (`logging_config.py:150-157`): cleanup only removes `JsonLogFormatter` handlers. — fixed (this commit): the pre-add cleanup no longer keys off the formatter type. `configure_logging` now stamps every handler it installs with a marker attribute (`_MANAGED_HANDLER_ATTR`, set in `_build_handler`), and on a `force=True` reconfigure it removes exactly the handlers carrying that marker — in both text and JSON modes — so repeated calls leave exactly ONE managed handler. Handlers a host application attached to the root logger are identified by the *absence* of the marker and are never removed; importing the library still never reconfigures logging. Same formatter/levels/stream and default (JSON) output otherwise. Regression tests (`tests/test_observability.py`): `test_configure_logging_text_mode_force_twice_installs_single_handler`, `test_configure_logging_text_mode_force_twice_does_not_double_emit`, `test_configure_logging_json_mode_force_twice_installs_single_handler`, `test_configure_logging_force_preserves_host_attached_handler`. No existing assertion changed; no detection algorithm or default verdict value affected.
- **SEC-7** — Redis limiter INCR/EXPIRE non-atomic (`rate_limit.py:117-126`): a crash between them leaves a TTL-less key → permanent lockout. Use `SET NX EX` + `INCR` or a Lua script. — fixed (this commit): `RedisRateLimiter.check` no longer does `INCR` then a separate `EXPIRE` (which could leave the counter key TTL-less if the process died between them, so that bucket would never expire → permanent lockout). It now arms the window TTL as part of key *creation* via `SET key 0 NX EX <window>` and then `INCR`s: the `NX EX` command only writes when the key is absent and sets the expiry in the same command, so the counter can never exist without a TTL — even under partial failure between the two commands (a crash after the `SET` leaves `key=0` with a live TTL that expires normally). A pre-existing key is untouched by the `NX` no-op, preserving its running window; limit/window semantics are identical (`SET NX EX` + `INCR` yields the same counts as the old `INCR` + conditional `EXPIRE`). The Lua/`EVAL` alternative was rejected because the offline `fakeredis` used in tests has no `eval` (no `lupa`), and the guardrails require tests to run offline. In-memory limiter unchanged; Redis stays optional/lazy-imported. Regression tests (`tests/test_security_rate_limit.py`): `test_redis_limiter_first_request_key_is_never_ttl_less`, `test_redis_limiter_ttl_armed_by_key_creation_even_before_incr`, `test_redis_limiter_window_reset_after_ttl_expiry`, `test_redis_and_in_memory_limiters_agree_on_sequence` (plus the pre-existing `test_redis_limiter_sets_expiry`). No existing assertion changed; no detection algorithm or default verdict value affected.
- **S1-1** — `include_self=False` cap off-by-one in hot buckets (`minhash_lsh_retriever.py:590-603`): self-chunk consumes a scoring slot before being filtered. — fixed (this commit): `query` now drops the self-chunk from `matched_counts` *before* the `max_candidates_per_query` hot-bucket cap is applied, instead of filtering it inside the scoring loop after the cap. The self-chunk collides in every band, so it ranked at the top of the count-ordered candidates and consumed one capped slot before being discarded — leaving `cap - 1` genuine candidates when the bucket was hot. Excluding it first makes the cap budget genuine (non-self) candidates as intended; the redundant in-loop `include_self` filter was removed. This is retrieval-completeness plumbing only: no MinHash/LSH algorithm, similarity math, or default value changed, and it can only make retrieval *more* complete (return a genuine candidate that was previously pushed out of a hot bucket by the self entry) — never change scores or the un-capped result set. `include_self=True` is unchanged, and the hot-bucket safety cap still bounds worst-case work. Regression tests (`tests/test_stage1_retrieval.py`): `test_query_self_chunk_does_not_steal_a_hot_bucket_slot`, `test_query_include_self_true_behavior_unchanged`, `test_query_hot_bucket_cap_bounds_genuine_candidates_with_self_present`. No existing assertion changed; no detection algorithm or default verdict value affected.
- **S1-2** — Uncaught `ValueError` if a stitched window exceeds `max_sequence_tokens` (`composer.py:196-199`); config-dependent (`stitcher_max_window_tokens > max_sequence_tokens`). — fixed (this commit): guarded on two levels. (1) Primary guard — a new `Stage2Settings` `model_validator(mode="after")` (`_validate_window_caps`) rejects any config where `stitcher_max_window_tokens > max_sequence_tokens` at settings-load/construction time with a clear pydantic `ValidationError`, since a stitched window may contain up to `stitcher_max_window_tokens` tokens but RKR-GST rejects any window over `max_sequence_tokens`. The shipped defaults are equal (`50_000 == 50_000`), which is valid and unchanged. (2) Safety net — `VerificationComposer.verify` now wraps the `self._engine.find_tiles(...)` call in a `try/except ValueError` (mirroring the existing `_stitch_or_empty` idiom): an oversized window pair is skipped with a `"skipped oversized window pair …"` warning instead of aborting the whole document pair with a raw `ValueError`. This covers the residual case where a composer/engine is built from explicitly mismatched constructor args that bypass the settings validator. No detection algorithm behavior changes for valid configs, and no default value changed. Regression tests: `tests/test_settings_fallback_stage2.py` (`test_stage2_settings_rejects_stitcher_window_over_sequence_cap`, `test_stage2_settings_allows_window_within_sequence_cap`) and `tests/test_stage2_verification.py` (`test_verification_composer_skips_oversized_window_without_crashing`). No existing assertion changed; no detection algorithm or default verdict value affected.
- **S1-3** — Redis metadata validator omits the non-finite-float check the in-memory one enforces (`redis_storage_backend.py:240-249`); reachable only via a direct `save_chunk_metadata`. — fixed (this commit): `RedisStorageBackend._validate_metadata` now mirrors the in-memory backend's final check — after the type check it rejects any non-finite float with `raise ValueError("metadata float values must be finite.")` guarded by `isinstance(value, float) and not math.isfinite(value)` (added `import math`). This is the *exact* rule and error message `InMemoryStorageBackend._validate_metadata` already enforced (`minhash_lsh_retriever.py:248-249`), so NaN/±inf metadata floats are now rejected identically by both backends, closing the validation-parity gap. Finite floats are unaffected and round-trip unchanged; the in-memory backend, the `StorageBackend` protocol, detection algorithms, and all default values are untouched — this only tightens a direct-call `save_chunk_metadata` path (the normal indexing path never produces non-finite floats). Redis stays optional/lazy-imported; tests use `fakeredis`. Regression tests (`tests/test_redis_backends.py`): `test_redis_storage_backend_rejects_non_finite_float_metadata` (nan/inf/-inf, parametrized), `test_redis_storage_backend_accepts_finite_float_metadata_unchanged`, `test_backends_agree_on_non_finite_float_metadata_rejection` (asserts both backends raise the same `ValueError` message for the same non-finite input). No existing assertion changed; no detection algorithm or default verdict value affected.
- **S4-2** — `_split_text_request` always records `token_count = 1` and mixes char/token weight units in `_aggregate_frames` (`embedding_engine.py:500`); triggers only for a single multi-thousand-char "token". — fixed (this commit): `_split_text_request` now records each char-split frame's real (whitespace) token count (`len(frame_text.split())`) instead of the hardcoded `min(1, len(frame_text)) == 1`, and weights it by `float(max(token_count, 1))` — the **token-unit** weight already used by `_split_token_request`. Previously the two producers fed `_aggregate_frames` (a weight-averaged combine) with different units: token frames carried token-count weights (single digits) while char-split frames carried `len(frame_text)` char-count weights (thousands). They mix within a *single* request only when `_split_token_request` delegates an oversized multi-thousand-char token to the char splitter (`embedding_engine.py:464`), where the char-scale frame weights swamped the sibling token frames — the narrow degenerate case the audit flagged. The fix makes both producers emit token-unit weights, so `_aggregate_frames` combines every frame in one consistent unit (no change to `_aggregate_frames` itself, which is unit-agnostic). **Output impact:** normal inputs produce a single frame per request, and a one-frame weighted average equals that frame's vector regardless of the weight value, so typical embeddings are unchanged (pinned by `test_single_frame_aggregation_is_weight_independent` and `test_normal_input_embedding_is_single_frame_and_deterministic`); only the degenerate multi-frame aggregation is corrected. The encoder, encoder default, detection algorithms, and all default values are untouched. Regression tests (`tests/test_stage4_semantic.py`): `test_split_text_frame_records_real_token_count_not_one`, `test_split_frames_carry_consistent_token_unit_weights`, `test_aggregate_frames_weights_by_the_single_unit`, `test_single_frame_aggregation_is_weight_independent`, `test_normal_input_embedding_is_single_frame_and_deterministic`. No existing assertion changed; no detection algorithm or default verdict value affected.
- **S4-3** — Redis embedding-cache LRU zset not pruned on TTL expiry (`redis_embedding_cache.py`); causes premature eviction / member leak, never a wrong verdict. — fixed (this commit): the LRU sorted set is now kept consistent with actually-live value entries on both paths. (1) Lazy-on-access — `get_many` collects keys whose value fetch returns `None` (expired via TTL, or never cached) and drops them from the LRU zset via the new `_prune_lru_members` helper (`zrem`, a no-op for non-members), so an expired key no longer lingers as a ghost after it is looked up. (2) Eviction-time — `_evict_if_over_capacity` now first partitions all zset members into live vs. dead by checking whether each underlying value key still `exists`, `zrem`s the dead ghosts, and computes `overflow`/selects the LRU victims from the **live** set only (`live[:overflow]`, preserving `zrange` oldest-first order). Previously `zcard` counted ghost members, so accumulated expired keys overstated the overflow and could prematurely evict a genuinely-live entry (and the ghost members leaked in the zset). With no ghosts present the eviction path is behavior-identical to before (all members live → `overflow == zcard - max_size`, same oldest-first victims), so normal set/get/hit/miss, TTL, and LRU-eviction behavior for live entries is unchanged. No embedding model, encoder default, detection algorithm, cache protocol, or default value changed; the in-memory cache is untouched and Redis stays optional/lazy-imported; tests use `fakeredis`. Regression tests (`tests/test_redis_backends.py`): `test_redis_embedding_cache_prunes_lru_member_on_expired_get`, `test_redis_embedding_cache_zset_reflects_live_entries_after_expiry`, `test_redis_embedding_cache_eviction_ignores_ghosts_and_keeps_live_entry`, `test_redis_embedding_cache_eviction_evicts_oldest_live_when_truly_over_capacity`. No existing assertion changed; no detection algorithm or default verdict value affected.

## Deferred (not bugs — planned next phase)

ai-text labeled-data sourcing, real model training, and an evaluation harness.
The ai_text head weights are intentionally untrained heuristic placeholders.
