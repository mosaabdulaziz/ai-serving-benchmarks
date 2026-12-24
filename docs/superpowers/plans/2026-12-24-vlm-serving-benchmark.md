# VLM Serving Benchmark Pack — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILLS: orchestrator runs `clean-swarm-implementer` (phase gates, test lock, verification sweep); worker dispatch uses `dispatching-parallel-agents` + `subagent-driven-development` briefs; every worker follows `test-driven-development`; the sweep follows `verification-before-completion`. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the standalone VLM serving benchmark pack described in the spec — a uv-managed Python package in `ai-serving` with a single CLI (`run_bench.py`) that simulates IRIS alarm workloads against any OpenAI-compatible engine and produces gated, reproducible comparison reports — fully testable on the dev box against a mock SSE server, with no GPU and no IRIS imports.

**Architecture:** One package `bench/` with thin, single-responsibility modules (profile → simulate → payloads → client → loadgen → results → report) over shared DTOs in `bench/types.py`. URL-first engine-agnostic client; pure-function gates and aggregation; stdlib mock server for local end-to-end tests. Built in clean-swarm phases: Phase 0 scaffold + typed stubs, Phase 1 contract tests authored and checksum-locked before any logic, Phase 2 parallel workers with disjoint file ownership, Phase 3 verification sweep.

**Tech Stack:** Python ≥ 3.12 (pinned to 3.12 via `.python-version`), uv (lockfile committed), httpx, numpy, Pillow, PyYAML, psutil, nvidia-ml-py (fallback `nvidia-smi` CLI), opencv-python-headless (mp4v), pytest + pytest-asyncio (dev), matplotlib (optional).

**Spec:** `docs/superpowers/specs/2026-12-24-vlm-serving-benchmark-design.md` (the spec is the binding authority; this plan argues from it).

## Global Constraints

Exact values, copied from the spec — every task's requirements implicitly include this section:

- **Standalone:** no import, file read, or path reference to `surveillance-new` or any IRIS data/config at runtime or in tests.
- **Python:** `requires-python = ">=3.12"`; `.python-version` pinned to `3.12`; `uv.lock` committed; deps exactly: `httpx`, `numpy`, `pillow`, `pyyaml`, `psutil`, `nvidia-ml-py`, `opencv-python-headless`; dev extra: `pytest`, `pytest-asyncio`; optional extra `plot`: `matplotlib`. No other runtime deps.
- **Prompt tiers (text tokens, targets):** short = 400, medium = 1400, long = 4000; alert tier uses the short–medium band (profile-defined). Parity gate: measured `usage.prompt_tokens` within ±5 % of target.
- **Image resolutions:** 768×432 (A), 384×384 (B crops), 1280×720 (C, D, F, G), 1600×900 (E); probe sizes 640×360 and 1024×484. JPEG quality 80. Byte bands (median): 1280×720 ≈ 80–200 KB, 768×432 ≈ 25–70 KB, 384×384 ≈ 10–30 KB, 1600×900 ≈ 100–300 KB.
- **Video:** 10 frames, 2.5 fps, `mp4v` codec, 1280×720, base64 `data:video/mp4` URI.
- **Sampling defaults (profile):** temperature 0.1–0.2, top_p 0.9, top_k 20, repetition_penalty 1.05, `reasoning_effort: "low"`; arbiter (Shape B) temperature 0.0.
- **Shapes and caps:** A max_tokens 160 (compact JSON incl. `frame_codes`); B 400 (arbiter JSON: `decision` enum, `confidence`, `evidence`); C-video/C-images 512 (detailed JSON incl. `frame_codes`); D16/D50 600 (streamed text, ≤50 images, camera headers); E 512; F 180 (plain text, 15 frames); G 512 (3 frames).
- **SLOs (profile defaults, as edited 2026-12-24):** Shape A p50 ≤ 1.0 s, p95 ≤ 2.0 s, p99 ≤ 4.0 s; degradation flag p95 > 2.0 s or p50 drift > 25 % over C=1; hard stop p99 > 15 s, goodput < 0.85 × λ, error > 2 %, or timeout; timeouts A 30 s, C 60 s, CPU cells 120 s; C p95 E2E ≤ 4.0 s; D E2E ≤ 30 s; B E2E ≤ 8 s; per-request `request_e2e_s`: A 2.0, B 12, C-video/C-images 4.0, D 30, E 15\*, F 15\*, G 10\* (\*provisional — reported, not enforced); E/F/G percentile SLOs provisional.
- **Weights:** A 0.30, C-video 0.15, C-images 0.15, B 0.15, D 0.10, F 0.05, E 0.05, G 0.05. Ranking requires coverage ≥ 80 %; unsupported/not-run shapes excluded, never zero.
- **Ramp:** GPU λ ∈ {0.5, 1, 2, 4, 6, 8, 12, 16, 24} req/s, CPU {0.05, …, 0.5}, 60–90 s/step, Shape A tier mix 30 % short / 50 % medium / 20 % long, 8 scenarios (perimeter intrusion, crowded scene, loitering, tailgating, vehicle in restricted zone, partially occluded person, low-light/night noise, false-alarm trigger).
- **Storm:** 25–50 alarms in 3–5 s over baseline λ. **Mixed:** continuous Shape A + periodic heavy shape.
- **Gates:** frame codes 3-digit, unique within a sequence, chronological; `pass` = exact ordered list; `fail` = subset/swap/duplicate/stale from this request's expected set; `inconclusive: code_unreadable` = missing/unparseable/foreign codes (never an engine fault); JSON-valid rate ≥ 99.9 %; schema-validity gate default `--gate-calls 20` per schema shape.
- **Aggregation (spec §7.3):** latency percentiles over valid completions only; timeouts censored at the timeout value, never dropped, always shown as rates; cell SLO breach = valid p95 over bound OR goodput ratio < 0.85 OR error rate > 2 %.
- **CLI exit codes:** 0 success, 1 runtime error, 2 gate failure / auto-stop disqualification.
- **Seeds:** deterministic; default seed 1234; same seed + profile ⇒ byte-identical requests.
- **Test lock:** all test files hashed (SHA-256) to repo-root `.test_lock.sha256` and committed before Phase 2; workers never edit test files.
- **Hygiene (Karpathy + antislop):** no decorative banners, no narration comments, no speculative abstractions, no broad `try/except` swallowing, no `# type: ignore` without a 1-line justification; shallow nesting; workers touch only owned files.

## Review Focus

Input classes / failure modes the spec implies but that no single module test would naturally own — each is pinned to a task below:

1. **Malformed or partial SSE streams** (keep-alive comment lines, chunks split mid-JSON, missing final usage chunk, abrupt `[DONE]`, empty stream) — the client must record `usage_missing` / `error_class` and never crash the load generator. Pinned by `tests/test_client.py` (Task 1.5) and mock-server scripts (Task 1.12).
2. **Empty and degenerate cells** (zero requests, all-failed cell, zero wall time) — `summarize_cell` must not divide by zero and must report 100 % error rate rather than crash. Pinned by `tests/test_results.py` (Task 1.7).
3. **Profile YAML defects** (missing required key, unknown shape reference, weight sum ≠ 1.0 warning, provisional SLO markers) — `load_profile` raises `ProfileError` naming the key path; provisional shapes are reported but not SLO-enforced. Pinned by `tests/test_profile.py` (Task 1.1).
4. **Client-side preparation under load** (lookahead pool starved, payload not ready at deadline) — `prep_ms` is charged to the request and the cell is flagged; scheduling lag never silently absorbs prep. Pinned by `tests/test_payloads.py` (Task 1.3) and `tests/test_loadgen.py` (Task 1.8).
5. **Engine capability misses** (`video_url: false`, `json_schema: false`, `stream_usage: false`) — the shape is marked `unsupported` with reason, `response_format`/`stream_options` are omitted from the request body, and no request is sent that the engine cannot honor. Pinned by `tests/test_cli.py` (Task 1.11) and `tests/test_client.py` (Task 1.5).

---

## File Structure

```text
ai-serving/
├── .python-version                  # 3.12
├── .gitignore                       # .venv/, __pycache__/, results/, *.pyc
├── .test_lock.sha256                # Phase 1 lock artifact (committed)
├── pyproject.toml / uv.lock
├── run_bench.py                     # thin wrapper: from bench.cli import main; raise SystemExit(main())
├── bench/
│   ├── __init__.py
│   ├── types.py                     # shared DTOs (Phase 0 — fully written, not stubbed)
│   ├── cli.py  profile.py  textgen.py  payloads.py  simulate.py
│   ├── client.py  loadgen.py  gates.py  results.py  report.py
│   ├── telemetry.py  adapters.py  servers.py  mock_server.py
├── profiles/iris.yaml               # workload profile (W1)
├── engines/{vllm,sglang,llama-server,ollama,ovms,generic}.yaml   # (W10)
├── tests/
│   ├── test_{profile,textgen,payloads,simulate,client,gates,results,loadgen,telemetry,adapters,servers,cli,mock_server}.py
│   ├── fixtures/{vllm_metrics.txt,sglang_metrics.txt}
│   └── integration/test_e2e.py
└── results/                         # gitignored; one dir per run
```

`bench/types.py` is the one addition to the spec's §9.1 layout: shared DTOs (`RequestSpec`, `RequestResult`, `PreparedPayload`, `GateOutcome`) live there so `simulate`, `client`, `gates`, and `loadgen` never import each other — the spec's dependency direction is preserved (`client` depends on types + profile data; `gates` are pure over spec + result).

## Execution Strategy (clean-swarm phases)

- **Phase 0 (orchestrator, serial):** Task 0.1 scaffold — `pyproject.toml`, `.python-version`, `.gitignore`, `run_bench.py`, `bench/types.py` (complete DTOs), typed stubs for every module (exact signatures, bodies `raise NotImplementedError`), empty `profiles/`, `engines/`, `tests/` dirs. Machine-checked stub gate: `uv sync` succeeds; `uv run python -c "import bench.<every module>"` exits 0; `uv run pytest --collect-only` collects with zero import errors.
- **Phase 1 (parallel test authors, serial lock):** Tasks 1.1–1.12 write contract tests from the pinned interfaces below — tests only, no implementation. Orchestrator then runs the red check (every failure must be `NotImplementedError`, never a collection error) and locks: SHA-256 of `tests/**` → `.test_lock.sha256`, committed.
- **Phase 2 (parallel workers, disjoint ownership):** Wave A — W1–W9 implement `bench/` modules against locked tests (each worker owns exactly its module + its test file must stay untouched). Wave B — W10 (servers + CLI + engine YAMLs) and W11 (mock server + end-to-end integration) run after Wave A lands, because their tests exercise the real modules end-to-end.
- **Phase 3 (verification sweep, orchestrator):** test-lock integrity → full suite → hygiene/DRY/antislop audit → edge-path check → manual dev checks (`mock-server` + `smoke`/`latency`/`report` against it, `pack --dump`) → retrospective if any `DESIGN_AMENDMENT_REQUEST` occurred.

**Worker brief rules (every Phase 2 dispatch):** the worker receives (1) its task section below as the requirements source, (2) the exact signatures it must implement, (3) its test file path, (4) these prohibitions: *Do NOT edit any file under `tests/`. Do NOT edit `pyproject.toml`, `uv.lock`, or any file outside your ownership list. Do NOT add dependencies, abstractions, or configurability beyond the pinned signatures. Do NOT dispatch subagents.* Workers run only their assigned tests plus, once, the full suite at the end. Impossible contract ⇒ stop and return `DESIGN_AMENDMENT_REQUEST: <file::symbol> | <exact error> | <minimal proposed fix>`; the orchestrator brings it to the user.

**Model tiering:** stubs/boilerplate and single-file mechanical slices → cheapest tier; `client`, `loadgen`, `cli`+`servers`, and the e2e slice → standard/capable tier; Phase 3 sweep and any final review → most capable available.

---

## Phase 0 — Scaffold

### Task 0.1: Package scaffold, shared DTOs, typed stubs

**Files:**
- Create: `pyproject.toml`, `.python-version`, `.gitignore`, `run_bench.py`, `bench/__init__.py`, `bench/types.py`
- Create (stubs, signatures only, bodies `raise NotImplementedError`): `bench/{cli,profile,textgen,payloads,simulate,client,loadgen,gates,results,report,telemetry,adapters,servers,mock_server}.py`
- Create (empty dirs with `.gitkeep`): `profiles/`, `engines/`, `tests/`, `tests/fixtures/`, `tests/integration/`
- Modify: none (README/BENCHMARK_PLAN.md untouched)

**Interfaces:**
- Produces: everything in `bench/types.py` (below) — every later task consumes these exact names and fields. All stub signatures from "Pinned module signatures" (end of this plan) exist and import cleanly.

**Content of `bench/types.py` (write completely, not a stub):**

```python
from dataclasses import dataclass, field

@dataclass(frozen=True)
class RequestSpec:
    request_id: str                 # "r-000001"
    shape: str                      # "A"|"B"|"C-video"|"C-images"|"D16"|"D50"|"E"|"F"|"G"
    scenario: str                   # scenario key from profile
    tier: str                       # "short"|"medium"|"long"|"alert"
    seed: int
    expected_codes: list[str]       # 3-digit codes, chronological order
    payload_refs: list[str]         # frame ids for pool lookup
    text_blocks: list[str]          # rendered text segments in message order (camera headers, suffix)
    image_slots: list[tuple[int, int, str]]  # (slot_index, width, height, role) role: "frame"|"crop"|"video"
    max_tokens: int
    temperature: float
    top_p: float
    top_k: int | None
    repetition_penalty: float
    reasoning_effort: str | None
    schema_key: str | None          # profile schema key or None
    stream: bool
    timeout_s: float

@dataclass
class PreparedPayload:
    image_uris: list[str]           # "data:image/jpeg;base64,..." in slot order
    video_uri: str | None           # "data:video/mp4;base64,..." for video_url shapes
    n_images: int

@dataclass
class RequestResult:
    request_id: str
    shape: str
    scenario: str
    tier: str
    t_sched: float                  # monotonic
    t_send: float
    t_first_token: float | None
    t_first_content: float | None
    t_last_token: float | None
    t_end: float
    usage: dict | None              # {"prompt_tokens": int, "completion_tokens": int} | None
    usage_missing: bool
    finish_reason: str | None
    http_status: int | None
    error_class: str | None         # "timeout"|"http"|"reset"|"empty"|"parse"|None
    text_excerpt: str               # first 2 KB of assembled content
    itl: dict                       # {"p50": float, "p95": float, "p99": float, "max": float,
                                    #  "gt_500ms": int, "gt_1s": int}  (all 0.0/0 when no tokens)
    n_images: int
    prep_ms: float
    censored: bool                  # True when the request hit its timeout

@dataclass(frozen=True)
class GateOutcome:
    valid: bool
    sla_met: bool
    frame_class: str                # "pass"|"fail"|"inconclusive"|"n/a"
    error_class: str | None
    reason: str                     # "" when fine
```

`run_bench.py`:

```python
from bench.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
```

`pyproject.toml` (hand-written, then `uv lock`): `[project] name = "ai-serving-bench"`, `requires-python = ">=3.12"`, the dependency list from Global Constraints; `[project.optional-dependencies] dev = ["pytest", "pytest-asyncio"]`, `plot = ["matplotlib"]`; `[project.scripts] run-bench = "bench.cli:main"`; `[tool.pytest.ini_options] asyncio_mode = "auto"`, `testpaths = ["tests"]`, `markers = ["requires_iris_yaml", "integration"]`.

**Steps:**
- [ ] Step 1: `uv python pin 3.12`; write `pyproject.toml`, `.python-version`, `.gitignore` (`.venv/`, `__pycache__/`, `results/`, `*.pyc`, `.pytest_cache/`).
- [ ] Step 2: `uv lock` then `uv sync --extra dev` — must exit 0 (this is the first machine check that every dependency has a 3.12 Windows wheel; if `opencv-python-headless` fails, pin the newest version that resolves and record it in the ledger — do not switch libraries).
- [ ] Step 3: Write `bench/types.py` and `run_bench.py` exactly as above.
- [ ] Step 4: Write the 14 stub modules with the exact signatures from "Pinned module signatures"; every function body is `raise NotImplementedError`.
- [ ] Step 5: Stub gate — Run: `uv run python -c "import bench.cli, bench.profile, bench.textgen, bench.payloads, bench.simulate, bench.client, bench.loadgen, bench.gates, bench.results, bench.report, bench.telemetry, bench.adapters, bench.servers, bench.mock_server, bench.types"`. Expected: exit 0, no errors. Run: `uv run pytest --collect-only -q`. Expected: "no tests ran", zero import errors.
- [ ] Step 6: Commit — `git add -A; git commit -m "chore: scaffold bench package with shared DTOs and typed stubs"`.

---

## Phase 1 — Contract test authoring (tests only; no implementation)

Test writers own **only** their test file(s) and `tests/fixtures/`. They write tests against the pinned signatures below and the spec; they never import implementation behavior beyond the stub signature (importing is fine — the stubs exist). Every test must fail at this stage with `NotImplementedError` (or, for mock-server/e2e tests, connection errors that resolve once implementation lands).

### Task 1.1: `tests/test_profile.py`

**Files:** Create `tests/test_profile.py`.

**Consumes:** `bench.profile` stub signatures; `profiles/iris.yaml` does not exist yet — the loader tests use a tmp-path fixture YAML written by the test itself (helper `write_minimal_profile(tmp_path) -> Path` inside the test file); the real `profiles/iris.yaml` conformance tests are marked `@pytest.mark.requires_iris_yaml` and skipped until W1 lands (they run in Phase 2/3).

**Test list (name → assertions):**
- `test_load_minimal_profile_returns_shapes_tiers_scenarios` — `load_profile(path)` returns `WorkloadProfile` with `shapes` dict keyed by shape name, `tiers` with the three tier names, `scenarios` non-empty.
- `test_missing_required_key_raises_profile_error` — YAML missing `shapes:` ⇒ `ProfileError` whose message contains `"shapes"`.
- `test_unknown_shape_reference_in_weights_raises` — weights naming shape `"Z"` ⇒ `ProfileError` containing `"Z"`.
- `test_weights_must_sum_to_one_within_tolerance` — weights summing to 0.9 ⇒ `ProfileError`; summing to 1.0 ± 1e-6 passes.
- `test_provisional_shapes_are_flagged` — shape with `provisional: true` has `sla is None` but still loads.
- `test_tier_targets_readable` — `profile.tiers["short"].target_tokens == 400`, `["medium"] == 1400`, `["long"] == 4000` (fixture values).
- `test_iris_yaml_conformance` (`@pytest.mark.requires_iris_yaml`) — loads real `profiles/iris.yaml`; asserts the Global Constraints table: shape A `max_tokens == 160`, `request_e2e_s == 2.0`, `timeout_s == 30.0`, resolution `(768, 432)`; A sla `{p50: 1.0, p95: 2.0, p99: 4.0}`; B `request_e2e_s == 12.0`, sla E2E 8.0; C `request_e2e_s == 4.0`, `timeout_s == 60.0`; D `request_e2e_s == 30.0`; eight scenarios present; weights match the Global Constraints list; ramp rates `{0.5,1,2,4,6,8,12,16,24}`.

**Steps:** write file → `uv run pytest tests/test_profile.py -q` → expect failures (`NotImplementedError` / skip for the conformance test) → commit `test: contract tests for profile loader`.

### Task 1.2: `tests/test_textgen.py`

**Files:** Create `tests/test_textgen.py`.

**Test list:**
- `test_static_prefix_identical_per_tier` — `static_prefix("medium", tier)` called twice ⇒ equal strings; different tiers ⇒ different strings.
- `test_filler_scaling_deterministic` — `render_system_prompt("long", scenario, cal)` twice with same inputs ⇒ identical strings.
- `test_dynamic_suffix_varies_by_scenario` — two scenarios ⇒ different suffixes containing their own camera/zone/detection tokens.
- `test_rendered_prompt_contains_scenario_slots` — rendered text contains the scenario's `zone_rule` and `alert_type` strings.
- `test_heuristic_scale_chars_per_token` — `heuristic_scale(400) == 1600` (4 chars/token fallback, exact value pinned).
- `test_calibration_roundtrip` — `save_calibration(path, cal)` then `load_calibration(path)` ⇒ equal `Calibration` dataclass; missing file ⇒ `None`.
- `test_calibration_controls_filler_length` — with `Calibration(tokens_per_filler_sentence=8.0, …)`, rendered long-tier prompt is longer than with 4.0.

### Task 1.3: `tests/test_payloads.py`

**Files:** Create `tests/test_payloads.py`.

**Test list:**
- `test_frame_dimensions_and_jpeg_format` — `make_frame(1, 1280, 720, "107")` ⇒ `Image.open(BytesIO(...)).size == (1280, 720)`, `format == "JPEG"`.
- `test_frames_unique_for_distinct_seeds` — seeds 1 vs 2 ⇒ different bytes.
- `test_code_plate_is_high_contrast` — bottom-right plate region (last 25 % width, last 20 % height) contains pixels < 30 and > 220 (black plate + bright segments).
- `test_video_ten_frames_at_2_5_fps` — `make_video([make_frame(i, 1280, 720, f"{100+i}") for i in range(10)])` written to tmp file, opened with `cv2.VideoCapture`: `count == 10`, `fps ≈ 2.5` (±0.2), frame size 1280×720.
- `test_pool_full_strategy_stats_in_band` — `PayloadPool(..., strategy="full", budget_mb=64)`, `prepare("C-images", ["r-1","r-2","r-3"])`, `stats()` ⇒ `strategy == "full"`, `count == 3`, median bytes for 1280×720 within 40 000–400 000 (wide band; tight band tuning is W3's job, the test only pins sanity).
- `test_pool_returns_prepared_payload_with_correct_uris` — `get("A", "r-1")` ⇒ `len(image_uris) == 1`, URI startswith `"data:image/jpeg;base64,"`; `get("C-video", …)` ⇒ `video_uri` startswith `"data:video/mp4;base64,"`.
- `test_lookahead_pool_blocks_until_ready` — `PayloadPool(strategy="lookahead")`, `prepare` schedules lazily; `get` returns a payload (may block briefly); no exception, `n_images` correct.
- `test_pool_budget_forces_lookahead` — `budget_mb=1` with a 10-frame shape ⇒ `stats()["strategy"] == "lookahead"`.

### Task 1.4: `tests/test_simulate.py`

**Files:** Create `tests/test_simulate.py`.

**Test list:**
- `test_gen_requests_deterministic_same_seed` — two calls with seed 1234, count 50 ⇒ identical `request_id`/`seed`/`scenario`/`tier`/`expected_codes` sequences.
- `test_expected_codes_unique_within_sequence` — every spec's `expected_codes` has unique 3-digit strings; sequence frames are chronological (indices increase with frame index for C-images).
- `test_tier_mix_matches_distribution` — 1000 specs, mix `{short: 0.3, medium: 0.5, long: 0.2}` ⇒ each within ±5 percentage points.
- `test_request_spec_fields_match_shape_defaults` — shape A spec: `max_tokens == 160`, `timeout_s == 30.0`, `stream is True`, one image slot 768×432.
- `test_poisson_schedule_mean_rate` — rate 10, duration 60 s, seed 7 ⇒ len within 60±15, mean gap ≈ 0.1 s (±20 %), all offsets in `[0, 60]`, sorted.
- `test_storm_schedule_burst_within_window` — `storm_schedule(baseline_rps=1, burst_count=40, burst_window_s=4, seed=3)` ⇒ ≥ 40 arrivals inside a 4 s window, total ≥ 40.
- `test_mixed_schedule_contains_both_shapes` — `mixed_schedule(rate_a=2, heavy_shape="C-images", heavy_every_s=10, duration_s=60, seed=5)` ⇒ returns A arrivals plus ≥ 5 heavy-shape arrivals, all sorted by time.

### Task 1.5: `tests/test_client.py`

**Files:** Create `tests/test_client.py`.

**Consumes:** pure functions `parse_sse_chunk`, `compute_itl`, `assemble_result` (pinned signatures) — no network.

**Test list:**
- `test_parse_sse_chunk_data_line` — `'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'` ⇒ parsed dict with `choices[0].delta.content == "hi"`.
- `test_parse_sse_chunk_ignores_comments_and_done` — `": keep-alive"` ⇒ `None`; `"data: [DONE]"` ⇒ `None` (or sentinel the assembler handles); malformed JSON ⇒ `None` (never raises).
- `test_assemble_result_ttft_before_ttfc_with_reasoning` — timeline with a reasoning chunk at t=1.0 then content chunk at t=1.4 ⇒ `t_first_token - t_send == 1.0`, `t_first_content - t_send == 1.4` (send=0).
- `test_assemble_result_role_only_chunk_ignored` — first chunk carries only `{"role":"assistant"}` ⇒ does not set `t_first_token`.
- `test_compute_itl_normalizes_and_finds_max_stall` — gaps `[0.1, 0.9, 0.2]` with 1 token each ⇒ `itl["max"] == 0.9`, `gt_500ms == 1`, `gt_1s == 0`; empty timeline ⇒ all zeros.
- `test_usage_missing_flag` — no usage chunk ⇒ `usage is None`, `usage_missing is True`.
- `test_usage_captured_from_final_chunk` — usage chunk with `prompt_tokens/completion_tokens` ⇒ stored in `usage`.
- `test_timeout_censored` — `assemble_result(..., error_class="timeout", timeout_s=30.0)` ⇒ `censored is True`, `t_end - t_send == 30.0` (censored at timeout).
- `test_error_classes` — httpx `ConnectError` ⇒ `"reset"`; HTTP 503 ⇒ `"http"` with `http_status == 503`; empty stream ⇒ `"empty"`.
- `test_stream_options_omitted_when_capability_off` — `StreamClient(base_url, stream_usage=False)` request body (captured via a stub transport) has no `stream_options` key; `stream_usage=True` ⇒ `stream_options == {"include_usage": True}`.
- `test_response_format_omitted_when_schema_none` — spec with `schema_key=None` ⇒ body has no `response_format`; with a schema ⇒ `response_format` present with `json_schema` type.

### Task 1.6: `tests/test_gates.py`

**Files:** Create `tests/test_gates.py`.

**Test list:**
- `test_classify_frame_codes_pass_exact` — returned `["107","233","391"]`, expected same ⇒ `"pass"`.
- `test_classify_frame_codes_fail_drop` — returned `["107","391"]` ⇒ `"fail"` (in-order subsequence of expected set).
- `test_classify_frame_codes_fail_swap` — returned `["233","107","391"]` ⇒ `"fail"`.
- `test_classify_frame_codes_fail_duplicate` — returned `["107","107","391"]` ⇒ `"fail"`.
- `test_classify_frame_codes_inconclusive_foreign` — returned contains `"999"` not in expected ⇒ `"inconclusive"`.
- `test_classify_frame_codes_inconclusive_missing_field` — parsed JSON lacks `frame_codes` ⇒ `"inconclusive"`.
- `test_validate_json_payload_ok_and_bad` — valid compact JSON against the profile's `compact` schema ⇒ `(True, "")`; prose text ⇒ `(False, <reason>)`; markdown-fenced JSON ⇒ `(False, …)` (fenced output is invalid, counted separately by the caller).
- `test_repetition_loop_detected` — `"the cat the cat the cat the cat the cat"` ⇒ `True`; normal sentence ⇒ `False`.
- `test_self_contradiction_detected` — parsed `{"verdict": "no_person", "person_count": 2}` against schema key `compact` ⇒ `True`; consistent pair ⇒ `False`.
- `test_evaluate_valid_and_sla_met` — HTTP 200, `finish_reason="stop"`, valid JSON, codes pass, `e2e_ms` under `request_e2e_s` ⇒ `GateOutcome(valid=True, sla_met=True, frame_class="pass")`.
- `test_evaluate_timeout_invalid` — `error_class="timeout"` ⇒ `valid=False`, `sla_met=False`, `error_class="timeout"`.
- `test_evaluate_length_finish_invalid` — `finish_reason="length"` ⇒ `valid=False` (truncated), reason mentions truncation.
- `test_evaluate_sla_breach` — valid but `e2e_ms > request_e2e_s * 1000` ⇒ `valid=True, sla_met=False`.
- `test_evaluate_plain_text_shape` — shape D spec with non-empty streamed text, `finish_reason="stop"` ⇒ valid; empty text ⇒ invalid.

### Task 1.7: `tests/test_results.py`

**Files:** Create `tests/test_results.py`.

**Test list:**
- `test_percentile_linear_interpolation` — `percentile([1,2,3,4], 0.5) == 2.5`; single value ⇒ that value; empty ⇒ `float("nan")` or `0.0` — pin: empty returns `0.0` (documented).
- `test_summarize_values_keys` — `summarize_values([...])` has keys `p50,p90,p95,p99,max,mean`.
- `test_derived_metrics` — result with `t_send=0, t_first_token=0.5, t_last_token=2.5, usage={"prompt_tokens":1500,"completion_tokens":201}` ⇒ `ttft_ms == 500`, `tpot_ms == 10.0` ((2.5−0.5)/200 s in ms), `prefill_tps == 3000`, `decode_tps == 100`.
- `test_summarize_cell_valid_only_percentiles` — 10 results, 2 with `error_class="timeout"` ⇒ E2E percentiles computed over the 8 valid only; `timeout_rate == 0.2`; `error_rate == 0.2`; `n_total == 10`.
- `test_summarize_cell_goodput` — 8 valid, 5 with `e2e_ms ≤ request_e2e_s*1000`, wall 4 s ⇒ `goodput == 1.25` req/s and `goodput_ratio` vs offered λ computed from wall and count.
- `test_summarize_cell_all_failed_no_division_error` — all results errored, wall 0.0 ⇒ returns dict with `n_valid == 0`, `error_rate == 1.0`, no exception (wall guarded: if wall ≤ 0, rates are 0.0).
- `test_summarize_cell_flags` — cell dict carries `gpu_contended`, `client_overloaded`, `usage_missing`, `censored_timeouts` keys.
- `test_jsonl_roundtrip` — `append_jsonl` × 3 then `read_jsonl` ⇒ 3 equal dicts.
- `test_write_manifest_includes_required_fields` — manifest JSON has `git_sha`, `profile_sha256`, `seed`, `model`, `base_url`, `command`, `timestamp`, `gpu` (may be null), `pool_stats`.

### Task 1.8: `tests/test_loadgen.py`

**Files:** Create `tests/test_loadgen.py`.

**Consumes:** a `FakeClient` defined **in the test file** implementing `async send(spec, payload, t_sched) -> RequestResult` and `async close()` — loadgen must accept any object with this shape (duck-typed; pinned in the signature below).

**Test list:**
- `test_closed_loop_runs_all_specs` — 10 specs, `n_workers=2`, `warmup=2` ⇒ 10 results (warmups returned separately or excluded — pin: `run_closed_loop` returns `(results, wall_s)` where `results` excludes warmup requests and `warmup_results` is a third element; simpler pin: returns a `CellRun` dataclass with `.results`, `.warmup_results`, `.wall_s`). Pin: `CellRun(results, warmup_results, wall_s)`.
- `test_closed_loop_results_count_matches_specs_minus_warmup` — exact counts.
- `test_open_loop_sends_per_schedule` — 20-item schedule, fake client records `t_sched` ⇒ 20 sends, each result's `t_sched` matches the schedule offset (± small epsilon), `prep_ms ≥ 0`.
- `test_open_loop_max_inflight_guard_flags_cell` — fake client that sleeps longer than the schedule interval ⇒ cell flagged `client_overloaded=True` (via returned `CellRun.flags`).
- `test_prep_ms_charged_when_payload_late` — pool stub whose `get` sleeps 50 ms ⇒ result `prep_ms ≥ 40` and `t_send - t_sched ≥ prep`.
- `test_auto_stop_check_triggers_on_p99_breach` — summary with valid p99 16 s vs threshold 15 ⇒ returns `"p99 > 15s"`-style reason (non-None).
- `test_auto_stop_check_triggers_on_goodput_ratio` — goodput ratio 0.5 < 0.85 ⇒ reason non-None.
- `test_auto_stop_check_triggers_on_error_rate` — error rate 0.05 > 0.02 ⇒ reason non-None.
- `test_auto_stop_check_passes_healthy_cell` — p99 3 s, ratio 0.9, error 0.0 ⇒ `None`.
- `test_knee_bracket_returns_last_pass_first_fail` — steps with pass flags `[T,T,F,T]` ⇒ bracket `(step2.rate, step3.rate)`; no fail ⇒ `None`.

### Task 1.9: `tests/test_telemetry.py` and `tests/test_adapters.py`

**Files:** Create `tests/test_telemetry.py`, `tests/test_adapters.py`, `tests/fixtures/vllm_metrics.txt`, `tests/fixtures/sglang_metrics.txt`.

**Fixtures:** `vllm_metrics.txt` — realistic Prometheus text with `vllm:num_requests_running`, `vllm:num_requests_waiting`, `vllm:gpu_cache_usage_perc`, `vllm:num_preemptions_total`, `vllm:prefix_cache_queries_total`, `vllm:prefix_cache_hits_total`, and histogram lines. `sglang_metrics.txt` — analogous SGLang-style lines (running/waiting/token usage).

**Test list (telemetry):**
- `test_host_sampler_fields` — `HostSampler().sample()` has `ram_used_mb`, `ram_total_mb`, `cpu_percent` ≥ 0.
- `test_gpu_sampler_graceful_without_nvml` — with NVML import patched to fail, `GpuSampler().available()` is `False` and `sample()` returns `{}` (no raise). (On the dev box NVML may import but fail to init — the test patches `pynvml.nvmlInit` to raise.)
- `test_quiet_gpu_check_flags_contended` — sampler stub reporting util 80 % ⇒ `{"gpu_contended": True, …}`; util 0 % ⇒ `False`.
- `test_sample_loop_writes_jsonl` — `sample_loop` with stub samplers, stop event set after ~2.5 s ⇒ `telemetry.jsonl` has ≥ 1 row with keys `t`, `gpu`, `host`.

**Test list (adapters):**
- `test_parse_vllm_metrics_fixture` — `parse_metrics("vllm", fixture_text)` ⇒ dict with `num_requests_running`, `num_requests_waiting`, `gpu_cache_usage`, `preemptions_total`, `prefix_cache_hit_rate` (hits/queries, guarded against divide-by-zero).
- `test_parse_sglang_metrics_fixture` — analogous keys present.
- `test_parse_unknown_adapter_returns_empty` — `parse_metrics("nonexistent", "…") == {}`.
- `test_missing_metric_keys_ignored` — fixture subset ⇒ present keys parsed, absent keys omitted (no KeyError).

### Task 1.10: `tests/test_servers.py`

**Files:** Create `tests/test_servers.py`.

**Test list:**
- `test_load_engine_yaml_parses_capabilities` — write a tmp engine YAML (vllm-shaped: `name`, `base_url`, `health_url`, `metrics_url`, `metrics_adapter: vllm`, `capabilities: {stream_usage: true, video_url: true, json_schema: true, extra_body: true}`, `launch: null`) ⇒ `load_engine(path)` returns `EngineProfile` with those fields.
- `test_load_engine_missing_file_raises` — `FileNotFoundError` (or `ProfileError` — pin: `ProfileError`).
- `test_wait_ready_polls_health_until_200` — against the mock server started in a fixture (Task 1.12's `serve` in a thread, or a stdlib `http.server` returning 200 after 3 polls) ⇒ `wait_ready(timeout_s=5)` is `True`.
- `test_wait_ready_times_out` — health endpoint never 200 ⇒ `False` within timeout.
- `test_start_stop_terminates_process` — `ServerHandle` launching `python -c "import time; time.sleep(60)"` ⇒ `start()` records cold-start seconds ≥ 0, `stop()` terminates it (process no longer alive within 5 s; on Windows verified via `psutil.Process(pid).is_running() is False`).

### Task 1.11: `tests/test_cli.py`

**Files:** Create `tests/test_cli.py`.

**Test list:**
- `test_parser_has_all_subcommands` — `build_parser()` parses `calibrate|pack|smoke|latency|sweep|ramp|storm|mixed|soak|report|mock-server` (each with minimal required args).
- `test_common_flags_parse` — `--engine vllm --base-url URL --model M --seed 1234 --shapes A,C-images --concurrency 1,4 --variant schema=off --variant visual_format=image_sequence --launch-arg --x --launch-arg --y` ⇒ parsed namespace with `variants == {"schema": "off", "visual_format": "image_sequence"}`, `launch_args == ["--x", "--y"]`, `rates == [0.5, 1.0, ...]` when `--rates 0.5,1,...`.
- `test_exit_code_success_is_zero` — `main(["mock-server", "--port", "0", "--self-test"])`-style path or monkeypatched runner ⇒ 0. Pin: `main` accepts an injectable `runner` for tests: `main(argv, runner=None)`.
- `test_exit_code_two_on_gate_failure` — runner returning gate-failure status ⇒ `main` returns 2.
- `test_exit_code_one_on_runtime_error` — runner raising `RuntimeError` ⇒ 1 (message printed to stderr, no traceback by default; `--debug` re-raises).
- `test_capability_miss_marks_unsupported` — engine YAML with `video_url: false` + `sweep --shapes C-video` ⇒ run summary records shape `C-video` with `unsupported: "video_url capability missing"`, zero requests sent for it, exit 0.
- `test_json_schema_off_omits_response_format` — `--variant schema=off` with `json_schema: true` engine ⇒ recorded request bodies (captured by mock server) contain no `response_format`.

### Task 1.12: `tests/test_mock_server.py` and `tests/integration/test_e2e.py`

**Files:** Create `tests/test_mock_server.py`, `tests/integration/test_e2e.py`.

**Consumes:** `bench.mock_server` (`MockScript`, `create_server`, `serve`) — the mock is test infrastructure but lives in `bench/` per the spec layout, so its unit tests are here.

**MockScript design (pin):** `MockScript` holds a list of scripted response recipes keyed by request order or matched on shape hints in the prompt text (the mock inspects `max_tokens`/message content minimally). Recipes: `{"kind": "stream", "tokens": [{"content": "..."}, {"reasoning_content": "..."}], "delay_ms": 20, "finish_reason": "stop", "usage": {"prompt_tokens": 1500, "completion_tokens": 42}, "include_usage": True}`; kinds also: `"invalid_json"`, `"frame_codes": {"echo": "exact"|"drop"|"swap"|"foreign"|"missing"}`, `"http_503"`, `"timeout"` (server sleeps past client timeout), `"empty"`, `"no_usage"` (omits usage chunk), `"malformed_chunk"` (emits a comment line and a truncated JSON chunk mid-stream).

**Test list (mock unit):**
- `test_mock_streams_sse_with_usage` — client (httpx, real loopback) receives chunks, final usage chunk, `[DONE]`; TTFT measurable.
- `test_mock_scripts_invalid_json_and_frame_variants` — each recipe kind produces the expected client-visible outcome (invalid text; codes dropped/swapped/foreign/missing; 503; timeout; empty; no usage; malformed chunk does not crash client).
- `test_mock_health_endpoint` — `GET /health` ⇒ 200.
- `test_mock_metrics_endpoint` — `GET /metrics` ⇒ 200 with vllm-adapter-parseable text when `metrics_adapter="vllm"` configured on the mock.

**Test list (e2e, marked `@pytest.mark.integration`):**
- `test_smoke_against_mock_passes_gates` — start mock in thread; run `main(["smoke", "--base-url", url, "--model", "mock", "--profile", <tmp valid profile>, "--out", tmpdir, "--gate-calls", "5"])` ⇒ exit 0; `summary.json` shows gates pass (frame codes exact via `echo: "exact"` recipe).
- `test_smoke_detects_frame_drop` — recipe `drop` ⇒ exit 2, summary frame gate `fail` count ≥ 1.
- `test_latency_sweep_writes_artifacts` — `main(["sweep", ..., "--shapes", "A", "--concurrency", "1,2", "--requests", "4"])` ⇒ run dir contains `manifest.json`, `requests.jsonl` (8 rows: 4 per concurrency), `summary.json` with two cells.
- `test_ramp_auto_stop_against_mock` — mock `timeout` recipe at high rate ⇒ ramp stops early with auto-stop reason recorded, exit 2.
- `test_report_generates_markdown` — `main(["report", rundir])` ⇒ `report.md` + `summary.csv` + `curves.csv` exist; report contains the gates table header.

**Steps (all Phase 1 tasks):** write tests → run them (`uv run pytest tests/<file> -q`) → confirm failures are `NotImplementedError`/connection-level, never collection errors → commit `test: contract tests for <module>`.

### Task 1.13: Red-phase check and test lock (orchestrator)

**Steps:**
- [ ] Step 1: Run `uv run pytest tests/ -q` — every failure must be `NotImplementedError` (or mock-connection errors in 1.10/1.12); zero collection errors; `--collect-only` count matches the test names listed above.
- [ ] Step 2: Lock — compute SHA-256 of every file under `tests/` (including fixtures), write repo-root `.test_lock.sha256` as `<sha256>  <relative/path>` lines (sha256sum format).
- [ ] Step 3: Commit — `git add tests .test_lock.sha256; git commit -m "test: contract suite for benchmark pack, locked"`.
- [ ] Step 4: Record in the ledger: test count, lock hash file path, red-phase evidence (one line of pytest output per failing module group).

---

## Phase 2 — Parallel implementation (disjoint file ownership)

**Wave A (parallel, W1–W9):** each worker owns exactly the listed files, implements against the locked tests, runs only its assigned test file during the loop, then the full suite once at the end. **Wave B (after Wave A merges, W10–W11):** integration-heavy slices.

Universal worker steps (applies to every W task; not repeated inside each):
1. Run assigned test file(s) — confirm red for the right reason.
2. Implement inside the pinned signatures; no signature changes (else `DESIGN_AMENDMENT_REQUEST`).
3. Assigned tests green; then `uv run pytest -q` full suite once — pre-existing failures from other slices' unfinished work are reported, not fixed.
4. Hygiene self-check: no slop comments, no dead code, no swallowed exceptions, no files outside ownership touched (`git status`).
5. Commit: `feat(<module>): <what>`.

### Task W1: `bench/profile.py` + `profiles/iris.yaml`

**Files (ownership):** Create `bench/profile.py`, `profiles/iris.yaml`. **Test:** `tests/test_profile.py` (incl. un-skip `requires_iris_yaml` via `-m ""` once iris.yaml exists).

**Produces (consumed by W2, W4, W8, W10, W11):** `ProfileError`, `ShapeSpec`, `PromptTier`, `WorkloadProfile`, `load_profile(path)`, and accessors exactly as in "Pinned module signatures".

**Implementation notes:**
- `iris.yaml` encodes the Global Constraints table verbatim: 9 shapes (A, B, C-video, C-images, D16, D50, E, F, G) with resolutions, visual paths, tiers, output contracts, `max_tokens`, concurrency grids (GPU `1,4,8,16` / CPU `1,2` for A and B; `1,4` / `1` for C, E, F, G; D16 `1`, D50 `1`), timeouts, `request_e2e_s`, `provisional: true` on E/F/G; SLO block (A p50/p95/p99 = 1.0/2.0/4.0, degradation p95 > 2.0 and drift > 25 %, hard stop p99 > 15 / goodput < 0.85 / error > 0.02); weights per Global Constraints; tiers 400/1400/4000 + `alert` tier (short–medium band, target 900); 8 scenarios with `key`, `zone_rule`, `alert_type`, `detections`, `chat_question` fields; 3 schemas (`compact`, `detailed`, `arbiter`) as OpenAI `json_schema` objects with `frame_codes` (array of strings) in compact and detailed, `decision` enum + `confidence` + `evidence` in arbiter; sampling defaults; ramp rates; storm/mixed defaults; seeds.
- Loader validates: required top-level keys, shape weight references, weight sum, tier targets positive, schema `json_schema` well-formed; errors name the YAML path.
- `ShapeSpec.sla` is `None` for provisional shapes; `request_e2e_s` still present (goodput uses it only when `enforce_slo` is true — provisional shapes report goodput but their `sla_met` does not gate ranking; encode via `provisional` flag consumed by W7/W10).

### Task W2: `bench/textgen.py`

**Files:** Create `bench/textgen.py`. **Test:** `tests/test_textgen.py`.

**Produces:** `static_prefix`, `dynamic_suffix`, `render_system_prompt`, `Calibration`, `load_calibration`, `save_calibration`, `heuristic_scale` (signatures pinned below); `FILLER_SENTENCES` (≥ 40 sentences), `INSTRUCTION_BANK`.

**Implementation notes:** corpus is surveillance-plausible (zone rules, alert semantics, JSON guidance, examples) — builder's wording choice (spec §13). Filler scaling: `n_filler = ceil(target_tokens / tokens_per_filler_sentence)`; with no calibration use `heuristic_scale` (4 chars/token). Static prefix per tier built from `INSTRUCTION_BANK` + fixed filler block so it is byte-identical across requests of the tier. Dynamic suffix renders scenario `zone_rule`, `alert_type`, detections, a clock string, camera id. Calibration cache JSON: `{"model_slug": ..., "tokens_per_filler_sentence": ..., "measured": {"short": n, "medium": n, "long": n}, "created_utc": ...}` under `profiles/calibrations/<slug>.json`.

### Task W3: `bench/payloads.py`

**Files:** Create `bench/payloads.py`. **Test:** `tests/test_payloads.py`.

**Produces:** `make_frame`, `draw_code`, `make_video`, `PayloadPool` (signatures pinned below).

**Implementation notes:**
- Scene: seeded `numpy` tonal bands + pseudo-objects (rect/ellipse people-vehicles) + mild Gaussian noise + vignette; noise amplitude tuned so median JPEG q80 sizes land in the Global Constraints bands (tune per resolution via a module-level amplitude table; the test only pins the wide sanity band).
- Seven-segment code: pure-Python segment map (no font files), white-on-black plate, bottom-right, ≥ 12 % of frame height per digit.
- MP4: `cv2.VideoWriter` with `mp4v`, fps 2.5, 1280×720, frames decoded from JPEG bytes; returns container bytes.
- `PayloadPool` strategies: `auto` → `full` if estimated bytes (raw × 1.37 base64 + JSON overhead × n_requests) ≤ budget, else `lookahead`. Full: generate all up front in `prepare()`. Lookahead: background producer thread fed by `prepare()`'s schedule; `get()` blocks on the ring; ring size `max(32, 2 * max_inflight)` or 30 s of arrivals, whichever larger. `stats()` per spec §5.2. Every payload's seed derives from `seed(global_seed, shape, request_id, frame_index)`; uniqueness verified within a pool (assert-by-construction via request counter in the seed).

### Task W4: `bench/simulate.py`

**Files:** Create `bench/simulate.py`. **Test:** `tests/test_simulate.py`.

**Produces:** `gen_requests`, `poisson_schedule`, `storm_schedule`, `mixed_schedule`, `next_codes` (signatures pinned below).

**Implementation notes:** `gen_requests` pulls scenario/tier by seeded RNG with the profile's tier mix, builds `RequestSpec` with shape defaults (max_tokens, timeout, sampling from profile, schema_key from shape's output contract), `expected_codes` via `next_codes` (3-digit, unique within a sequence, chronological for multi-frame shapes), `text_blocks` rendered via `textgen.render_system_prompt` + scenario suffix + camera headers for D-shapes (mirroring IRIS `_build_chat_messages` order: system, then per-camera text header + image blocks), `image_slots` per shape table. Schedules return sorted float offsets (seconds); Poisson via `random.Random(seed).expovariate`.

### Task W5: `bench/client.py`

**Files:** Create `bench/client.py`. **Test:** `tests/test_client.py`.

**Produces:** `parse_sse_chunk`, `compute_itl`, `assemble_result`, `StreamClient` (signatures pinned below).

**Implementation notes:**
- `StreamClient.send`: record `t_send = time.monotonic()`; POST `{base_url}/chat/completions` with `stream=True` (+ `stream_options` iff capability on), `response_format` iff `schema_key` and engine supports json_schema; parse SSE line-by-line from `response.aiter_lines()`; per chunk: `parse_sse_chunk` → classify deltas (content / reasoning_content / role-only) → update timeline `[(t, content_chars, reasoning_chars, tokens_est)]`; tokens_est per chunk = 1 (normalized later against `usage.completion_tokens` share of total chars, min 1 — implement `assemble_result`'s distribution).
- Errors: `httpx.TimeoutException` ⇒ `error_class="timeout"`, `censored=True`, `t_end = t_send + timeout_s`; `ConnectError`/`ReadError` ⇒ `"reset"`; non-200 ⇒ `"http"` + status; stream ends with zero token chunks ⇒ `"empty"`; JSON decode failure of assembled text is a gates concern, not a client error.
- `assemble_result(timeline, usage, finish_reason, http_status, error_class, spec, timeout_s)` is pure and owns all metric math (TTFT/TTFC/ITL/censoring) so tests need no network.
- No retries, ever (spec §9.2). `close()` closes the httpx client.

### Task W6: `bench/gates.py`

**Files:** Create `bench/gates.py`. **Test:** `tests/test_gates.py`.

**Produces:** `classify_frame_codes`, `validate_json_payload`, `is_repetition_loop`, `detect_self_contradiction`, `evaluate` (signatures pinned below). Pure functions only.

**Implementation notes:** `evaluate(spec, result, shape, request_e2e_s)` implements spec §7.3 validity rules + §10 gate-2 classification + SLA check; JSON shapes require parse + schema validity + required fields + `frame_codes` classification when the schema carries them; plain-text shapes (D, F) require non-empty stripped content and no repetition loop; `finish_reason != "stop"` ⇒ invalid (truncated); frame classification per the exact pass/fail/inconclusive rules in Global Constraints. Repetition detector: any 3-gram repeated ≥ 5 consecutive times. Self-contradiction: `verdict`/`decision` vs count fields per schema key (`compact`: `verdict` vs `person_count`; `arbiter`: `decision` vs `confidence` > 0.9 with `evidence` empty is NOT a contradiction — only field-vs-field inconsistencies listed in the profile schema's `contradiction_rules`).

### Task W7: `bench/results.py`

**Files:** Create `bench/results.py`, `bench/report.py` (report.py is a thin re-export/compat shim in Phase 2; real report content lands in W10's CLI flow — actually: **report rendering belongs to W10**; W7 owns `results.py` only. W10 owns `bench/report.py`.) **Test:** `tests/test_results.py`.

**Produces:** `percentile`, `summarize_values`, `derived_metrics`, `summarize_cell`, `append_jsonl`, `read_jsonl`, `write_manifest`, `CellRun` (signatures pinned below).

**Implementation notes:** percentiles via `numpy.percentile(..., method="linear")`; `derived_metrics` per the pinned test values; `summarize_cell` implements spec §7.3 exactly: percentiles over valid completions; secondary censored percentile set under key `percentiles_censored`; goodput and `goodput_ratio = goodput / (n_total / wall_s)` when wall > 0 else 0.0; error taxonomy counts (timeout/http/reset/empty/invalid_json/truncated/frame_fail/repetition); flags dict; guard wall ≤ 0. `write_manifest` collects git sha (`git rev-parse HEAD` via subprocess, null when unavailable), profile sha256, versions, GPU info via telemetry if importable (null on dev box), pool stats, command line (`sys.argv`), timestamp. Cell summaries also carry the spec §7.4 sanity checks when server metrics are available: `reconciliation_gap_ms` (client E2E vs server queue+prefill+decode) and `littles_law_ok` (avg in-flight ≈ achieved λ × mean E2E).

### Task W8: `bench/loadgen.py`

**Files:** Create `bench/loadgen.py`. **Test:** `tests/test_loadgen.py`.

**Produces:** `run_closed_loop`, `run_open_loop`, `auto_stop_check`, `knee_bracket`, `CellRun` (re-exported from results or defined here — pin: **defined in `results.py`**, loadgen imports it).

**Implementation notes:**
- `run_closed_loop(client, specs, pool, n_workers, warmup, shape_slo)` → `CellRun`: `asyncio.Semaphore`-free worker pattern — `warmup` extra specs run first and are excluded; measured requests dispatched to `n_workers` coroutines pulling from a queue; each request: `payload = pool.get(shape, request_id)` (charged as `prep_ms` around `t_send`), then `client.send(spec, payload, t_sched=loop.time())`.
- `run_open_loop(client, specs, pool, schedule, max_inflight, deadline_s)` → `CellRun`: precomputed offsets; each arrival scheduled at `t0 + offset`; if the scheduler falls behind (now > offset + tolerance) the request still sends but `scheduling_lag` grows and `client_overloaded` flag set when lag p99 > 1 s or in-flight ≥ max_inflight; no request is dropped.
- `auto_stop_check(cell_summary, thresholds, baseline_summary)` → `str | None`: p99 > hard-stop, goodput ratio < 0.85, error rate > 0.02, or p50 drift > 25 % over baseline (when baseline given).
- `knee_bracket(step_summaries)` → `(last_pass_rate, first_fail_rate) | None` using the same breach rule.

### Task W9: `bench/telemetry.py` + `bench/adapters.py`

**Files:** Create `bench/telemetry.py`, `bench/adapters.py`. **Test:** `tests/test_telemetry.py`, `tests/test_adapters.py`.

**Implementation notes:** `GpuSampler` tries `pynvml` (`nvmlInit`, device handle, util/mem/clock/power/temp per sample); on any failure falls back to `nvidia-smi --query-gpu=... --format=csv,noheader,nounits` subprocess; `available()` False and `sample()` `{}` when both fail (dev box safe). `HostSampler` via `psutil`. `quiet_gpu_check(sampler, seconds=2.0)` samples and flags `gpu_contended` when util > 10 % or other compute apps present. `sample_loop` writes 1 Hz JSONL rows `{"t":…, "gpu":{…}, "host":{…}, "engine":{…}}` until stop event. `adapters.parse_metrics(adapter, text)`: line-oriented Prometheus-text parser; `vllm` and `sglang` adapters map fixture keys per Task 1.9; unknown ⇒ `{}`; missing keys omitted; prefix-cache hit rate guarded (queries 0 ⇒ 0.0).

### Wave B — after Wave A is committed

### Task W10: `bench/servers.py` + `bench/cli.py` + `bench/report.py` + `engines/*.yaml`

**Files:** Create `bench/servers.py`, `bench/cli.py`, `bench/report.py`, `engines/{vllm,sglang,llama-server,ollama,ovms,generic}.yaml`. **Tests:** `tests/test_servers.py`, `tests/test_cli.py`.

**Consumes:** W1 `load_profile`, W7 results writers, W8 loadgen, W9 adapters/telemetry, W5 client.

**Implementation notes:**
- `EngineProfile` dataclass + `load_engine(name_or_path)`: `engines/<name>.yaml` when a bare name; YAML fields per spec §9.3 (name, display_name, default_model, base_url, health_url, metrics_url, metrics_adapter, capabilities{stream_usage, video_url, json_schema, extra_body}, launch{argv template with `{model}`/`{port}`/`{base_url}`, env, cwd, ready_timeout_s, log_file} or null). Engine YAMLs carry commented recommended launch flags (vLLM `--max-num-batched-tokens 8192` + pixel caps; SGLang `--mm-feature-config`; llama-server ctx/slots; OVMS single-request note) — comments only, argv templates minimal and working-shaped.
- `ServerHandle`: `async start(model)` spawns `launch.argv` via `asyncio.create_subprocess_exec` (process group on POSIX, `CREATE_NEW_PROCESS_GROUP` on Windows), polls `health_url` until 200 or `ready_timeout_s`, returns cold-start seconds; `stop()` terminates and waits (psutil kill fallback); context-manager safe.
- `cli.main(argv=None, runner=None)`: argparse with the 11 subcommands and the exact common flags from spec §9.4 (including `--variant k=v` repeatable → dict, `--launch-arg` repeatable → list, `--rates` CSV → floats); subcommand handlers build the run dir `results/<UTC>_<engine>_<model-slug>_<command>/`, write manifest, run the suite (calibrate → textgen probes with `max_tokens=1`; pack → generate sample payloads/prompts and `--dump` dir; smoke → gate probes per spec §10 with `--gate-calls`; latency/sweep → `run_closed_loop` per shape × N; ramp → baseline phase (10 warm N=1 requests or `--baseline-run`) then Poisson steps with `auto_stop_check`; storm/mixed per schedules; soak → duration-bounded mixed loop with drift summary; report → render markdown from run dirs) and return exit codes 0/1/2. The `smoke` handler also runs the report-only `?`-bug probe (spec §10 gate 5: requests at 640×360 and 1024×484, flag `?` runs and next-request recovery, never a disqualifier) and the cutoff checks (Shape A > 30 s / C > 120 s ⇒ disqualified, exit 2). Capability misses mark shapes `unsupported` with reason and skip them (Review Focus #5). Telemetry + adapters sampled at 1 Hz during runs unless `--skip-telemetry`.
- `report.py`: `render_report(run_dirs, out_path, weights_override=None)` → `report.md` with gates table, closed-loop tables (spec §9.6 column list), ramp curves, storm/mixed/soak sections when present, tier scorecard per spec §7.3 (capacity = MSG for A else best stable closed-loop goodput; `shape_score` normalized within model/weight-format class; coverage ≥ 80 % to rank; unsupported/not_run excluded), and the IRIS capacity-translation row (proactive windows/s × 4 s, alarm checks/min, chat turns/min); `summary.csv` + `curves.csv` always; PNG only when matplotlib importable.
- Soak drift: first-decile vs last-decile throughput/E2E in the soak summary.

### Task W11: `bench/mock_server.py` + finish `tests/integration/test_e2e.py`

**Files:** Create `bench/mock_server.py`. **Test:** `tests/test_mock_server.py`, `tests/integration/test_e2e.py`.

**Consumes:** nothing from `bench/` except `types.py` (mock is standalone stdlib).

**Implementation notes:** stdlib `http.server.ThreadingHTTPServer` + a handler implementing `POST /v1/chat/completions` (SSE streaming per `MockScript` recipes: chunked `data: {...}\n\n` writes with `Delay`s, final usage chunk when scripted, `data: [DONE]`, `Content-Type: text/event-stream`), `GET /health` (200), `GET /metrics` (vllm-shaped text when configured). `MockScript` recipe kinds exactly as pinned in Task 1.12 (`stream`, `invalid_json`, `frame_codes` echo/drop/swap/foreign/missing, `http_503`, `timeout`, `empty`, `no_usage`, `malformed_chunk`); recipe selection: by request order (list) or by matching a hint substring in the prompt (e.g. shape tag the simulator embeds — the mock matches `"__shape:A__"`-style markers if present, else round-robin). `serve(port, script=None)` blocks; `create_server(port, script)` returns the server for threads. CLI `mock-server --port N [--script path.json] [--self-test]` wires this up (the `--self-test` flag runs 3 scripted requests through the real `StreamClient` and exits 0/1 — used by `test_exit_code_success_is_zero`).

---

## Phase 3 — Verification sweep (orchestrator, `verification-before-completion`)

### Task 3.1: Test-lock integrity + full suite

- [ ] Step 1: Recompute SHA-256 of every file under `tests/` and diff against `.test_lock.sha256` (PowerShell: `Get-ChildItem tests -Recurse -File | ForEach-Object { (Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower() + "  " + $_.FullName }`). Expected: zero differences — any change is an unauthorized test edit; investigate before anything else.
- [ ] Step 2: `uv run pytest -q` (full suite, including `requires_iris_yaml` and `integration` marks). Expected: 0 failed, 0 errors. Record the exact counts as evidence.

### Task 3.2: Hygiene, DRY, antislop audit

- [ ] Step 1: Scan the whole diff (`git diff <phase0-base>..HEAD`) for: decorative banner comments, narration comments, `TODO`, `# type: ignore` without a 1-line justification, bare/broad `except:` swallowing, dead code, duplicated helpers across slices (the Phase 3 DRY audit the clean-swarm skill requires).
- [ ] Step 2: Fix findings in place (orchestrator may edit any file here — tests included only if a test itself violates hygiene, never its assertions), re-run Task 3.1 Step 2, commit `chore: hygiene sweep`.

### Task 3.3: Edge-path / fault-injection check

- [ ] Step 1: For each Review Focus line (malformed SSE, empty cell, profile defect, pool starvation, capability miss), run the named test targeted: `uv run pytest tests/test_client.py::test_parse_sse_chunk_ignores_comments_and_done tests/test_results.py::test_summarize_cell_all_failed_no_division_error tests/test_profile.py::test_missing_required_key_raises_profile_error tests/test_payloads.py::test_pool_budget_forces_lookahead tests/test_cli.py::test_capability_miss_marks_unsupported -v`. Expected: all pass.
- [ ] Step 2: Confirm hot paths (`assemble_result`, `compute_itl`, `classify_frame_codes`, `auto_stop_check`, `parse_metrics`) each have ≥ 1 fault/edge test; any gap gets a test added **before** any code change (amend lock: re-hash and commit the updated `.test_lock.sha256` with a ledger note).

### Task 3.4: Manual dev checks on the mock server (no GPU)

- [ ] Step 1: `uv run run_bench.py mock-server --port 9999 --self-test` in background ⇒ exit 0.
- [ ] Step 2: `uv run run_bench.py pack --dump results/pack_preview` ⇒ sample frames (open one manually), an mp4, and rendered prompts exist; prompt tiers visibly differ in length.
- [ ] Step 3: `uv run run_bench.py smoke --base-url http://127.0.0.1:9999/v1 --model mock --out results/dev_smoke --gate-calls 5` ⇒ exit 0.
- [ ] Step 4: `uv run run_bench.py sweep --base-url http://127.0.0.1:9999/v1 --model mock --shapes A,C-images --concurrency 1,2 --requests 4 --out results/dev_sweep` ⇒ exit 0; artifacts present.
- [ ] Step 5: `uv run run_bench.py ramp --base-url http://127.0.0.1:9999/v1 --model mock --shape A --rates 1,2 --step-seconds 5 --out results/dev_ramp` ⇒ exit 0 with baseline + 2 steps recorded.
- [ ] Step 6: `uv run run_bench.py report results/dev_smoke results/dev_sweep results/dev_ramp` ⇒ `report.md`, `summary.csv`, `curves.csv` written; gates and closed-loop tables render.
- [ ] Step 7: Record every command + exit code as sweep evidence. `results/` stays gitignored.

### Task 3.5: Retrospective + handoff report

- [ ] Step 1: If any `DESIGN_AMENDMENT_REQUEST` occurred, append one root-cause line per amendment to `docs/superpowers/specs/RETROSPECTIVE.md`.
- [ ] Step 2: Report to the user: test counts, lock integrity result, sweep evidence, file links, and what remains for the Ubuntu RTX 5090 Stage-0 dry run (real engine validation, SGLang/llama-server metric-name pinning, JPEG-band tuning confirmation, provisional E/F/G SLOs).

---

## Pinned module signatures (the Phase 2 contract)

Exact names — workers implement these bodies; changing any name/signature is a `DESIGN_AMENDMENT_REQUEST`, not an edit.

```python
# bench/profile.py
class ProfileError(ValueError): ...
@dataclass(frozen=True)
class PromptTier: name: str; target_tokens: int
@dataclass(frozen=True)
class ShapeSpec:
    name: str; n_images: int; resolution: tuple[int, int]; visual_path: str  # image_url|video_url|image_sequence
    tier: str; output_contract: str  # compact|detailed|arbiter|text
    max_tokens: int
    concurrency_gpu: tuple[int, ...]; concurrency_cpu: tuple[int, ...]
    timeout_s: float; request_e2e_s: float
    sla: dict | None          # {"p50": s, "p95": s, "p99": s}; None when provisional
    provisional: bool
    schema_key: str | None    # "compact"|"detailed"|"arbiter"|None
@dataclass(frozen=True)
class WorkloadProfile:
    path: Path
    shapes: dict[str, ShapeSpec]; tiers: dict[str, PromptTier]
    scenarios: dict[str, dict]; schemas: dict[str, dict]
    weights: dict[str, float]; thresholds: dict; sampling: dict
    schedules: dict; seeds: dict
def load_profile(path: str | Path) -> WorkloadProfile

# bench/textgen.py
@dataclass(frozen=True)
class Calibration:
    model_slug: str; tokens_per_filler_sentence: float
    measured: dict[str, int]; created_utc: str
FILLER_SENTENCES: list[str]; INSTRUCTION_BANK: dict[str, list[str]]
def static_prefix(tier_name: str, tier: PromptTier) -> str
def dynamic_suffix(scenario: dict, camera: str, clock: str) -> str
def render_system_prompt(tier_name: str, scenario: dict, calibration: Calibration | None) -> str
def heuristic_scale(target_tokens: int) -> int          # == ceil(target_tokens * 4)
def load_calibration(path: Path) -> Calibration | None
def save_calibration(path: Path, cal: Calibration) -> None

# bench/payloads.py
def make_frame(seed: int, width: int, height: int, code: str) -> bytes   # JPEG q80
def draw_code(img: Image.Image, code: str) -> None                       # seven-segment, no fonts
def make_video(frames_jpeg: list[bytes], fps: float = 2.5) -> bytes      # mp4v container bytes
class PayloadPool:
    def __init__(self, profile: WorkloadProfile, seed: int, strategy: str = "auto",
                 budget_mb: int = 1024, max_inflight: int = 16): ...
    def prepare(self, shape: str, request_ids: list[str]) -> None
    def get(self, shape: str, request_id: str) -> PreparedPayload
    def stats(self) -> dict      # {"strategy","count","min_bytes","median_bytes","max_bytes"}

# bench/simulate.py
def next_codes(rng: random.Random, n: int) -> list[str]                  # unique 3-digit codes
def gen_requests(profile: WorkloadProfile, seed: int, count: int,
                 shape: str | None = None,
                 tier_mix: dict[str, float] | None = None) -> list[RequestSpec]
def poisson_schedule(rate: float, duration_s: float, seed: int) -> list[float]
def storm_schedule(baseline_rps: float, burst_count: int, burst_window_s: float,
                   seed: int) -> list[float]
def mixed_schedule(rate_a: float, heavy_shape: str, heavy_every_s: float,
                   duration_s: float, seed: int) -> list[tuple[float, str]]  # (t, shape)

# bench/client.py
def parse_sse_chunk(line: str) -> dict | None
def compute_itl(timeline: list[tuple[float, int, int]]) -> dict
def assemble_result(*, spec: RequestSpec, timeline: list[tuple[float, int, int]],
                    usage: dict | None, finish_reason: str | None, http_status: int | None,
                    error_class: str | None, t_send: float, t_end: float,
                    timeout_s: float, text: str) -> RequestResult
class StreamClient:
    def __init__(self, base_url: str, api_key: str = "EMPTY", stream_usage: bool = True,
                 json_schema: bool = True, timeout_s: float = 30.0,
                 model: str = "default", schemas: dict | None = None): ...
    async def send(self, spec: RequestSpec, payload: PreparedPayload, t_sched: float) -> RequestResult
    async def close(self) -> None

# bench/gates.py
def classify_frame_codes(returned: list[str], expected: list[str]) -> str  # pass|fail|inconclusive
def validate_json_payload(text: str, schema: dict | None) -> tuple[bool, str]
def is_repetition_loop(text: str) -> bool
def detect_self_contradiction(parsed: dict, schema_key: str) -> bool
def evaluate(spec: RequestSpec, result: RequestResult, shape: ShapeSpec,
             request_e2e_s: float, schema: dict | None = None) -> GateOutcome

# bench/results.py
def percentile(values: list[float], p: float) -> float        # empty -> 0.0; numpy linear
def summarize_values(values: list[float]) -> dict             # p50,p90,p95,p99,max,mean
def derived_metrics(r: RequestResult) -> dict                 # ttft_ms,ttfc_ms,tpot_ms,e2e_ms,prefill_tps,decode_tps
def summarize_cell(results: list[RequestResult], outcomes: list[GateOutcome],
                   shape: ShapeSpec, wall_s: float,
                   offered_lambda: float | None = None) -> dict
@dataclass
class CellRun:
    results: list[RequestResult]; warmup_results: list[RequestResult]
    wall_s: float; flags: dict
def append_jsonl(path: Path, row: dict) -> None
def read_jsonl(path: Path) -> list[dict]
def write_manifest(run_dir: Path, **fields) -> Path

# bench/loadgen.py
async def run_closed_loop(client, specs: list[RequestSpec], pool: PayloadPool,
                          n_workers: int, warmup: int, shape: str) -> CellRun
async def run_open_loop(client, specs: list[RequestSpec], pool: PayloadPool,
                        schedule: list[float], shape: str,
                        max_inflight: int = 64) -> CellRun
def auto_stop_check(cell_summary: dict, thresholds: dict,
                    baseline_summary: dict | None = None) -> str | None
def knee_bracket(step_summaries: list[dict]) -> tuple[float, float] | None

# bench/telemetry.py
class GpuSampler:
    def available(self) -> bool
    def sample(self) -> dict
class HostSampler:
    def sample(self) -> dict
def quiet_gpu_check(sampler: GpuSampler, seconds: float = 2.0) -> dict
async def sample_loop(samplers: dict, path: Path, interval_s: float = 1.0,
                      stop: asyncio.Event | None = None) -> None

# bench/adapters.py
ADAPTERS: dict[str, Callable[[str], dict]]
def parse_metrics(adapter: str, text: str) -> dict

# bench/servers.py
@dataclass(frozen=True)
class EngineProfile:
    name: str; display_name: str; default_model: str; base_url: str
    health_url: str; metrics_url: str; metrics_adapter: str
    capabilities: dict; launch: dict | None
def load_engine(name_or_path: str) -> EngineProfile
class ServerHandle:
    def __init__(self, profile: EngineProfile, model: str): ...
    async def start(self) -> float                 # cold-start seconds
    async def wait_ready(self, timeout_s: float) -> bool
    async def stop(self) -> None

# bench/report.py
def render_report(run_dirs: list[Path], out_path: Path | None = None,
                  weights_override: dict[str, float] | None = None) -> Path

# bench/cli.py
def build_parser() -> argparse.ArgumentParser
def main(argv: list[str] | None = None, runner=None) -> int   # 0 ok, 1 runtime, 2 gate/auto-stop

# bench/mock_server.py
@dataclass
class MockScript: recipes: list[dict]
def create_server(port: int, script: MockScript | None = None,
                  metrics_adapter: str | None = None) -> ThreadingHTTPServer
def serve(port: int, script: MockScript | None = None) -> None
```

---

## Handoff

- Plan complete: `docs/superpowers/plans/2026-12-24-vlm-serving-benchmark.md`.
- Execution method is already specified by the user (clean-swarm + dispatched agents with skills), so the only open choice before Phase 0 is **where the work lands**: the repo is on `main` with untracked `BENCHMARK_PLAN.md` and `docs/`. Recommended: commit the spec + plan on `main` first (documentation only), then create branch `feat/benchmark-pack` for all implementation commits. Alternative: an isolated worktree via `using-git-worktrees`.
- After approval: Phase 0 (orchestrator scaffold) → Phase 1 test fan-out (parallel test-writer agents) → red check + lock → Phase 2 waves A/B (parallel workers, disjoint ownership) → Phase 3 sweep → hand back with evidence for the Ubuntu Stage-0 dry run.
