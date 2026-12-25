# Retrospective — VLM Serving Benchmark Pack

**Date:** 2026-12-24
**Phase 2:** no `DESIGN_AMENDMENT_REQUEST` was raised; the locked contract suite
(`.test_lock.sha256`, 16 files) held across all worker slices.

Phase 3 verification surfaced five integration defects that per-module locked
tests could not see. One root-cause line each, for future design passes:

1. **Frame-code seam.** `PayloadPool` drew code digits independently of
   `RequestSpec.expected_codes`; mock-based tests echo the `__codes:` prompt
   marker, so the mismatch was invisible until real-engine reasoning.
   *Lesson:* a cross-module invariant (drawn codes == expected codes) needs an
   integration test, not only per-module tests.
2. **Reindex drift.** The CLI reassigns `request_id` per cell (ramp/storm/
   mixed); recomputing `expected_codes` without also rewriting the embedded
   `__codes:` marker made frame gates inconclusive.
   *Lesson:* derived data embedded in multiple `RequestSpec` fields must be
   updated atomically.
3. **Mock schema fidelity.** The `frame_codes` recipe returned frame-codes-only
   payloads, invalid under `additionalProperties: false` profiles (iris
   compact/detailed/arbiter), so manual gates diverged from locked tests.
   *Lesson:* dev mocks must model the `response_format` schema they advertise.
4. **Auto-stop scope.** Ramp treated p50 drift — a spec §6.2 *degradation flag* —
   as a hard stop, diverging from the spec's hard-stop list (p99 / goodput /
   error / timeout).
   *Lesson:* pin auto-stop triggers to the spec table, not broader plan prose.
5. **Health-probe timing.** `wait_ready` could return before the server observed
   a probe under load, making `calls["count"] >= 1` flaky.
   *Lesson:* timing-sensitive health checks need a bounded grace so "at least one
   probe" is observable.

**Known gap carried to Stage-0:** `--no-stream` is accepted and recorded but
inert (the `StreamClient` always streams); a non-streaming cross-check needs
client work beyond the pinned signature.

---

## Audit & Bug-Fix Pass (2026-12-25)

A full audit against the design spec and implementation plan surfaced and fixed
the following bugs and misconceptions (covered by `tests/test_regressions.py`,
with all 16 original locked test files untouched):

1. **`PayloadPool` lookahead deadlock & unbounded RAM.** `prepare()` blocked
   on `len(pending) >= capacity` before starting the producer thread, and
   `get()` never evicted retrieved payloads. Fixed by queueing IDs immediately,
   bounding `len(prepared) <= capacity` inside `_produce()`, and popping on
   `get()` in lookahead mode.
2. **Prefix-cache defeat & unwired calibration.** `gen_requests()` called
   `render_system_prompt()`, which embedded per-scenario `dynamic_suffix()` in
   the system message (defeating prefix caching and duplicating the suffix) and
   ignored loaded calibration files. Fixed via `static_prefix_calibrated()` and
   loading/passing `Calibration` in `cli.py`.
3. **ITL normalized by characters, not tokens.** `compute_itl()` divided chunk
   gaps by character counts (~4× under-reporting). Now distributes
   `usage.completion_tokens` proportionally by char share (falling back to 1
   token/chunk when usage is missing).
4. **Chat D-shape message interleaving.** `_build_messages()` grouped all camera
   headers before all images instead of interleaving each header with its frame
   group.
5. **`--no-stream` and `extra_body` capability.** Resolved the Stage-0
   `--no-stream` gap in `StreamClient`, `cli.py`, and `mock_server.py`. Gated
   `top_k`/`repetition_penalty`/`reasoning_effort` on `capabilities.extra_body`
   and implemented `--variant visual_format=...`.
6. **Open-loop `goodput_ratio` & scheduling lag separation.** `summarize_cell()`
   now divides goodput by `offered_lambda` when provided (and adds per-cell ITL
   and throughput fields). `run_open_loop()` now records scheduling lag before
   `_fetch_payload()` so `prep_ms` is never absorbed into lag.
7. **CLI orchestration bugs.** Fixed double `serve_forever()` in `mock-server`;
   wired `EngineMetricsSampler` into telemetry and propagated `gpu_contended`;
   enriched `requests.jsonl` with derived latency/throughput and lag metrics;
   skipped unsupported capabilities in `smoke` and recorded `frame_gate_inconclusive`
   and `prompt_tokens_by_shape`; applied `tier_mix` and separated knee SLO breach
   from hard-stop in `ramp`; added baseline + `hol_interference_ratio` and
   per-shape `offered_lambda` in `mixed`; added verification probe in `calibrate`.
8. **Report scorecard normalization & capacity translation.** Fixed
   `_scorecard_section()` to normalize each shape's capacity against the best
   engine for the same model class (instead of within a single engine), require
   `goodput_ratio >= 0.85`, sort ties by coverage, prefer per-cell ITL, display
   mixed HOL ratio, and add the IRIS capacity translation table.
