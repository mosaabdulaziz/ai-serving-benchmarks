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
