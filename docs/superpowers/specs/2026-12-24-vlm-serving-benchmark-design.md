# Standalone VLM Serving Benchmark Pack — Design

**Date:** 2026-12-24
**Repo:** `F:\IRIS\ai-serving` (git repo `ai-serving-benchmarks`)
**Inputs:** `VLM_SERVING_TRICKS_AND_FRAMEWORKS.md` (serving-tool shortlist and workload tiers), `VLM_ASSOCIATION_RECORD_REPLAY_PLAN.md` (record/replay separation), `F:\IRIS\ai-serving\BENCHMARK_PLAN.md` (original load-test plan: metrics, shapes, thresholds), and exploration of `surveillance-new/app/analyzer.py`, `vlm_arbiter.py`, `config.yaml`.

---

## 1. Intent and why

Pick the best OpenAI-compatible VLM serving framework(s) for IRIS's workload — per hardware tier — with numbers we trust, using a **standalone benchmark pack** that has no runtime dependency on the IRIS repo, its data, or its config.

IRIS mixes two serving regimes (short-output 1-image alarm checks; prefill-heavy 10–50-image calls) and deploys on five hardware tiers (RTX 5090 32 GB, RTX PRO 6000 96 GB shared, 8 GB consumer GPU, Jetson AGX Orin, CPU-only). The pack simulates IRIS's alarm traffic (camera IDs, zones, detections, prompt sizes, arrival patterns) so the harness can compare engines (vLLM, SGLang, llama-server, Ollama, OVMS) on the same reproducible workload.

## 2. Goals, non-goals, anti-goals

**Goals**
1. One standalone Python project in `ai-serving` (`pyproject.toml`, pinned deps, single CLI). No imports or file reads from `surveillance-new`.
2. Synthetic workload that is faithful where serving performance depends on it: text token lengths, prompt/block structure, image resolutions and byte sizes, output caps, JSON schema shape, streaming mode.
3. Full metric suite: per-request latency decomposition (TTFT/TTFC/TPOT/ITL/max-stall/E2E), throughput and goodput, engine internals (`/metrics`), resources (GPU/VRAM/power/host RAM), load/degradation (knee RPS, burst recovery, head-of-line interference), stability (soak drift/leaks/hangs).
4. Correctness gates that disqualify speed numbers (token parity, frame order, JSON validity, cache leakage, quiet GPU).
5. Engine-agnostic: any OpenAI-compatible endpoint via `--base-url`; optional engine launch templates; URL-first so a server can be started externally.
6. Reproducible: fixed seeds, run manifest, raw per-request JSONL + 1 Hz telemetry + summary JSON + markdown report.
7. Testable locally without GPU (mock streaming server + unit tests).

**Non-goals**
- Semantic model accuracy (missed people, false alarms, verdict correctness vs BF16). Deferred to a later labelled-window phase; this pack only checks protocol/structural validity.
- Installing engines or downloading/quantizing models (launch templates are operator-edited).
- Multi-node, tensor-parallel, or cloud-API benchmarking.
- A web UI/dashboard.

**Anti-goals (failure modes to avoid)**
- Numbers distorted by image reuse / unintended cache hits, client bottleneck, disk I/O, background GPU load, or engine-specific harness hacks.
- Drift between simulated workload and IRIS call shapes (token counts, image counts, block order, output caps, schemas).
- Results that cannot be reproduced or audited (missing manifest/raw logs).

## 3. Constraints and environment

- Target run host: Ubuntu, RTX 5090 32 GB, Core i9-14900K (CPU runs included where feasible). Other tiers run the same harness via `--base-url`.
- Dev machine: Windows, 6 GB Quadro RTX 3000 — harness developed and tested against a mock server only.
- Python ≥ 3.12, `uv`-managed. Dependencies: `httpx`, `numpy`, `Pillow`, `PyYAML`, `psutil`, `nvidia-ml-py` (fallback `nvidia-smi` CLI), `opencv-python-headless` (mp4v encoding), `pytest` (dev); `matplotlib` optional for PNG plots.
- IRIS facts embedded as profile defaults (from code inspection, not imported at runtime):
  - `analyzer.analyze()`: system prompt first; visual block (`image_url` sequence or `video_url` mp4 data URI); 10 frames / 4 s interval → 2.5 fps; `jpeg_quality: 80`; local max_tokens 512–1024; `describe_alert` max_tokens 180, 15 frames; `chat_multi` max_tokens 600, `stream=True`, labeled cameras, up to 50 images, 45 s search cap; temperature 0.1–0.2, top_p 0.9, top_k 20, repetition_penalty 1.05, `reasoning_effort` low.
  - `vlm_arbiter`: 2–6 crops, `max_wait_s` 12 s (default), `request_timeout_s` 30 s, `num_predict` 400, temperature 0.0, verdict JSON (`decision`, `confidence`, `evidence`).
  - Six workload families named in the plan: alarm validator, 10-frame video, 10-frame images, 3-frame `vlm`, 16/50-image chat, 6-crop MTMC, plus hazard annotation and alert description.

## 4. Approaches considered

1. **Synthetic simulator-first pack (chosen).** Everything lives in `ai-serving`: declarative profile, seeded alarm/prompt/image generator, async client, loadgen, telemetry, gates, report. No IRIS imports, no data files. Deterministic and portable. Trade-off: prompts are IRIS-like, not byte-identical; mitigated by token-length calibration + structural/byte-size fidelity (§5).
2. **Frozen IRIS export.** Export real prompt templates, schemas and frames to static files in the pack. Higher wording fidelity, but stale over time, carries IRIS data, adds bytes, and buys nothing for serving-cost comparisons (compute depends on token/image/schema shape, not wording). Rejected as an architecture; the profile layer still makes it easy to paste a new static profile later.
3. **Thin harness + external load tools (k6/Locust).** Less scheduling code, but per-token SSE timing, unique payload-per-request, and response gates are awkward across a tool boundary. Rejected.

**Decision on the fidelity trade-off (explicit):** synthesize both text and images. Exact prompt wording is not load-bearing for serving cost; token counts, structure, image pixels/bytes, output caps and schema shape are. Those are synthesized to target and verified with calibration + gates.

## 5. Synthesized workload fidelity

**What affects serving performance and therefore must be faithful**

| Factor | How the pack reproduces it |
|---|---|
| Text prompt token length | Calibrated to profile targets per model's tokenizer (§5.1) |
| Prompt structure | Static system prefix per tier (prefix-cache friendly) + dynamic per-alarm suffix (camera, clock, zone rules, detections, history rows); chat has interleaved camera-header text blocks between image groups, mirroring `_build_chat_messages` |
| Image count & ordering | Shape-defined; `image_url` blocks in order, camera headers for chat, `video_url` single mp4 for C-video |
| Image pixels | Exact resolutions: 768×432, 1280×720, 1600×900, 384×384 crops, plus 640×360 and 1024×484 probes |
| Image bytes / codec | JPEG quality 80; procedural texture tuned so encoded sizes land in realistic bands (logged); mp4 built like IRIS: 10 frames, 2.5 fps, `mp4v`, base64 `data:video/mp4` |
| Output caps & schema shape | `max_tokens` per shape; strict `json_schema` structures sized to compact (~85 tok) / detailed (~350–500 tok) / arbiter verdict (~50–80 tok) target shapes; ON/OFF schema variants |
| Sampling params | temperature, top_p, top_k, repetition_penalty, `reasoning_effort` matching profile |
| Image uniqueness | Every timed request gets new image bytes (seed + request id + frame code); only the static system prefix repeats |

**What synthesis cannot cover (out of scope):** semantic model accuracy and OCR reliability on real scenes. Frame codes are drawn as large seven-segment digits so the frame-order gate tests ordering, not OCR difficulty; if a model cannot read codes, that is reported separately as `code_unreadable`, not silently treated as an engine failure.

### 5.1 Synthetic text and length calibration

- **Corpus:** a small deterministic bank of IRIS-like surveillance instruction sentences (zone rules, alert semantics, JSON guidance, examples) + filler paragraphs assembled from sentence templates. No LLM needed.
- **Tiers (text tokens, target):** short ≈ 400, medium ≈ 1,400 (alarm validator total), long ≈ 4,000 (proactive/chat system prompt). Targets live in the profile.
- **Structure:** each request renders `static_prefix` (identical for every request of a tier — so prefix caching behaves as in production) + `dynamic_suffix` (short, varies per alarm scenario/time/camera).
- **Calibration (`run_bench.py calibrate`):** per model, send one cheap `max_tokens=1` text-only chat probe per tier and read `usage.prompt_tokens`; scale the filler count until measured tokens land within ±5 % of the tier target. Result cached in `profiles/calibrations/<model-slug>.json` and reused across engines serving the same model (vLLM/SGLang/llama-server with identical tokenizer). Without calibration the harness warns and uses a chars-per-token heuristic. Image tokens are model-processor-determined and always logged from `usage.prompt_tokens`.
- **Gates:** measured prompt tokens per tier within ±5 % of target; same-model prompt tokens within 5 % across engines (catches silent frame drops, resizing, context truncation).

### 5.2 Procedural images, codes, mp4

- **Scene builder:** seeded Pillow/numpy composition — tonal background bands, pseudo-objects (rectangles/ellipses as people/vehicles/structures), mild noise, vignette; a high-contrast black plate with a 3-digit seven-segment code (no font file dependency). Frames in a sequence get distinct codes in chronological order.
- **Uniqueness:** `seed(global_seed, shape, request_id, frame_index)` + request counter; verified unique bytes within a pool.
- **Sizes:** JPEG q80; tune noise/texture amplitude until median encoded sizes are in realistic bands (e.g. 1280×720 ≈ 80–200 KB, 768×432 ≈ 25–70 KB, 384×384 ≈ 10–30 KB, 1600×900 ≈ 100–300 KB). Pool stats (count, min/median/max bytes) recorded in the manifest.
- **Pool and strategy:** per cell, the estimated payload bytes (raw + base64/JSON overhead) decide the strategy. If the whole cell's unique payloads fit in the pool budget (`--pool-budget-mb`, default 1024), they are generated and wrapped (data URIs, mp4) before timing starts into an in-RAM pool (`pool_strategy: full`); generation time is logged outside measurement. Otherwise (long ramps, soak, mixed/D50 runs) a **bounded lookahead ring** is used (`pool_strategy: lookahead`): a background producer generates payloads ahead of the arrival schedule (default lookahead `max(32, 2 × max_inflight)` items or 30 s of arrivals, whichever is larger), and any payload not ready at its deadline is charged to that request's `prep_ms` so scheduling lag never silently absorbs client-side preparation. For video_url, the mp4 is encoded once per payload variant and stored as bytes; data-URI wrapping is part of payload preparation.
- **MP4:** `cv2.VideoWriter` `mp4v`, 2.5 fps, 10 frames at 1280×720, matching IRIS `_frames_to_mp4`; per-frame codes distinct so video sampling drops are caught.

### 5.3 Alarm simulator

Deterministic seeded generator producing request specs (shape, prompt tier, scenario, seed, payload references, rendered messages, params, expected gate facts). Eight alarm scenarios: perimeter intrusion, crowded scene, loitering, tailgating, vehicle in restricted zone, partially occluded person, low-light/night noise, false-alarm trigger (pet/shadow/foliage). Scenario metadata fills dynamic prompt slots and varies chat questions/search phrasing. Same seed + profile ⇒ byte-identical requests on every engine.

## 6. Workload profile (`profiles/iris.yaml`)

Profile is data, not code: prompt tiers, scenarios, shapes, schemas, SLOs, load grids, thresholds, report weights, seeds. Defaults below are tunable.

### 6.1 Shapes

| Shape | Simulates | Images | Visual path | Prompt tier | Output contract | max_tokens | Closed-loop N (GPU / CPU) |
|---|---|---|---|---|---|---|---|
| A | Alarm validator | 1 × 768×432 | image_url | short/medium/long mix | compact verdict JSON (~85 tok, incl. `frame_codes`) | 160 | 1,4,8,16 / 1,2 |
| B | Vehicle arbiter | 6 × 384×384 crops | 6 image_url blocks | medium | arbiter JSON (`decision` enum, `confidence`, `evidence`) | 400 | 1,4,8,16 / 1,2 |
| C-video | Proactive scene analysis | 10 × 1280×720 | one mp4 (`video_url`, 2.5 fps, mp4v) | long | detailed incident JSON (≤512, incl. `frame_codes`) | 512 | 1,4 / 1 |
| C-images | Same 10 frames | 10 × 1280×720 | 10 image_url blocks | long | same as C-video | 512 | 1,4 / 1 |
| D16 / D50 | Chat / backward search | 16 or 50 × 1280×720, labeled cameras | image_url blocks + camera headers | long | streamed free text | 600 | 1 (50 where context fits) |
| E | Hazard annotation | 1 × 1600×900 | image_url | medium | detailed incident JSON | 512 | 1,4 / 1 |
| F | Alert description | 15 × 1280×720 | image_sequence | alert template (short–medium) | plain text | 180 | 1,4 / 1 |
| G | `vlm` preset 3-frame | 3 × 1280×720 | image_sequence | medium | detailed JSON | 512 | 1,4 / 1 |

- L1 ramp uses Shape A with a mixed prompt-tier distribution (default 30 % short / 50 % medium / 20 % long) and the 8 scenarios.
- Request `model`, `max_tokens`, sampling params, `extra_body`, `response_format` come from the profile + engine capability flags (e.g. omit `response_format` if unsupported; log it).
- Variants tested via flags, not separate profiles: `schema=on|off` (Shape A), `visual_format=video_url|image_sequence` (Shape C), schema on/off for generic shapes where meaningful.

### 6.2 SLOs and decision weights (profile defaults)

| Setting | Default |
|---|---|
| GPU alarm SLA (Shape A) | p50 ≤ 1.0 s, p95 ≤ 2.0 s, p99 ≤ 4.0 s |
| GPU degradation flag | p95 > 2.0 s or p50 drifts > 25 % above C=1 baseline |
| GPU ramp hard stop | p99 > 15 s, valid goodput < 0.85 × target λ, error rate > 2 %, or request timeout |
| Timeouts | Shape A 30 s, Shape C 60 s, CPU cell 120 s (percentile-censored, not dropped) |
| Proactive cadence (Shape C) | p95 E2E ≤ 4.0 s (provisional, profile-tunable) |
| Chat / search (Shape D) | E2E ≤ 30 s cap |
| Vehicle arbiter (Shape B) | E2E ≤ 8 s (`max_wait_s` default) |
| E/F/G | provisional, profile-tunable (reported, not enforced until confirmed) |
| Per-request SLA deadline (`sla.request_e2e_s`) | A 2.0 s (its p95 bound), B 12 s, C-video/C-images 4.0 s, D 30 s, E 15 s\*, F 15 s\*, G 10 s\* (\*provisional) — the single-request cutoff used by goodput |
| Goodput@SLA | valid requests (definition in §7.3) with E2E ≤ the shape's per-request deadline ÷ wall time |
| Max sustainable goodput (MSG) | max λ with goodput ≥ 0.85 × offered λ, error ≤ 2 %, percentile SLO met |
| Report weights (default) | A 0.30, C-video 0.15, C-images 0.15, B 0.15, D 0.10, F 0.05, E 0.05, G 0.05 (configurable; raw per-shape numbers always shown) |

## 7. Metrics (canonical definitions)

All timing from streaming SSE via `stream=True` + `stream_options: {"include_usage": true}` where the engine supports it. Per request, client monotonic timestamps.

### 7.1 Per-request latency

| Metric | Definition | Notes |
|---|---|---|
| Scheduling lag | `t_send − t_sched` (open-loop only) | If lag p99 is large, the client is the bottleneck and the cell is flagged invalid |
| Prep time | payload serialization only; payloads/pools built outside measurement | Reported separately so it is not charged to the engine |
| TTFT | `t_first_token − t_send` | First chunk with any token delta (content, reasoning, or tool); role-only/empty chunks ignored |
| TTFC | `t_first_content − t_send` | First visible `content` delta; differs from TTFT when reasoning tokens precede content (Qwen3) |
| TPOT | `(t_last_token − t_first_token) / (completion_tokens − 1)` ms/tok | Uses server `usage.completion_tokens` (includes reasoning tokens); inverse is per-request decode tok/s |
| ITL | gap between consecutive token-bearing chunks, normalized per token (chunk gap ÷ estimated tokens in chunk) | Report p50/p95/p99; **max stall** = longest raw gap; counts of stalls > 500 ms / > 1 s |
| E2E latency | `t_stream_end − t_send` | Deadline/SLO metric |
| Prefill rate | `prompt_tokens / TTFT` tok/s | Includes vision encoding and queue time |
| Decode rate | `(completion_tokens − 1) / (t_last − t_first)` tok/s | |
| Queue wait | Server-side queue time from `/metrics` where exposed | Splits TTFT into waiting vs prefilling |
| Vision-encoder overhead | TTFT(image prompt) − TTFT(text-only prompt with equal total prompt tokens) | Isolates image encode/preprocess cost (optional probe per shape tier) |
| Latency breakdown | queue / prefill / decode shares of E2E (server metrics when present, else TTFT vs decode split) | Tells where an engine loses |
| Amortized latency per image | E2E ÷ n_images | Cross-shape comparison |
| Cold start | launch → `/health` ready → first successful completion | Measured only when harness launched the server |
| Cache-cold vs warm | first call vs steady-state calls with static prefix | Prefix-cache benefit |

Reported at **p50 / p90 / p95 / p99 / max + mean**. Timeouts are **censored at the timeout duration** and never dropped; timeout/error counts accompany every percentile.

### 7.2 Throughput and capacity (per cell = engine × shape × N or λ)

| Metric | Definition |
|---|---|
| Completed req/s | finished requests ÷ wall |
| Valid-JSON req/s | completions passing schema + frame-order gates ÷ wall |
| Goodput@SLA | valid requests meeting shape SLO ÷ wall (headline) |
| Aggregate output tok/s | Σ completion_tokens ÷ wall |
| Aggregate prefill tok/s | Σ prompt_tokens ÷ wall |
| Images/s | Σ images processed ÷ wall |
| Achieved concurrency / batch occupancy | server-side running & waiting requests avg/p95 vs offered N (from `/metrics`; fallback: client in-flight) |
| Knee RPS | open-loop bracket [last passing λ, first failing λ] where p95 E2E breaches SLO or p50 drifts > 25 % over C=1 |
| Max sustainable goodput (MSG) | max λ meeting the goodput criterion above |
| Overload behavior | throughput at 2× knee ÷ throughput at knee; reject (503) vs queue (timeout) classification |
| Burst recovery | time from burst end until rolling p95 ≤ 1.1 × baseline and queue = 0 |
| HOL interference ratio | Shape A p95 while Shape C runs concurrently ÷ Shape A p95 alone |
| Batching efficiency | throughput at N ÷ (N × single-request throughput) |
| Prefix-cache hit rate & gain | cached prompt tokens ÷ prompt tokens (server metric); warm vs cold ΔTTFT and throughput |
| Schema overhead % | `json_schema` ON vs OFF: E2E/TPOT/throughput delta |
| Format overhead % | `video_url` vs `image_sequence` delta on Shape C |
| Throughput per GB VRAM / per W | req/s ÷ peak VRAM delta; requests ÷ J (from 1 Hz power sampling) |
| Sustained drift | first-decile vs last-decile throughput/E2E over soak |
| IRIS capacity translation | proactive windows/s × 4 s ⇒ concurrent proactive cameras; alarm checks/min; chat turns/min |

### 7.3 Aggregation rules

**Valid request** (shape-dependent):
- JSON shapes (A, B, C, E, G): HTTP 200, stream finished, `finish_reason` = `stop` (not `length`), schema-valid JSON, required fields present, and — where the schema carries `frame_codes` — codes matching the expected ordered list (§10 gate 2).
- Plain-text shapes (D, F): HTTP 200, `finish_reason` = `stop`, ≥ 1 visible content token, non-empty after strip, not a repetition loop.
- Any HTTP/connection error, empty stream, or timeout is invalid.

**SLA-met request:** valid AND E2E ≤ `sla.request_e2e_s` (§6.2). Goodput@SLA = SLA-met requests ÷ wall time. Percentile SLA targets are checked separately on the valid-completion population; both results are reported.

**Latency percentiles:** computed over **valid completions only**. Timeouts and other failures are excluded from percentiles and reported as `timeout_rate` / `error_rate` / `invalid_rate` beside every table; a secondary "all attempts, timeouts censored at the timeout value" percentile set is also stored in `summary.json`. A cell breaches its SLO (and fails the knee check) when any of: valid-completion p95 E2E > the shape's p95 bound, goodput ratio < 0.85, or error rate > 2 % (timeouts count as errors). Fast failures therefore can neither lower p95 nor hide behind it.

**Engine scorecard:** for each engine×model and shape, the capacity figure is (a) open-loop MSG from `ramp` for Shape A, or (b) the best closed-loop cell `goodput@SLA` over the shape's concurrency grid that satisfies the stability criterion (goodput ratio ≥ 0.85, error rate ≤ 2 %, percentile SLO met). A missing capability or missing run marks the shape `unsupported` / `not_run`: excluded from numerator and denominator, never silently zero. `shape_score = capacity ÷ max capacity across engines in the same model/weight-format class` (0–100 %). Tier score = Σ weight × shape_score over supported, run shapes with weights renormalized over them; `coverage` = share of total weight covered. Engines sort by tier score among those with coverage ≥ 80 %; coverage is shown beside every score and equal scores favour higher coverage. Weights and the cutoff are profile/report settings.

**Baselines:** `mixed` runs a short Shape A-alone baseline phase (default 10 requests at the same λ_A; `--baseline-seconds` override) before the mixed phase, or reuses `--baseline-run DIR`. `ramp` runs its C=1 baseline (default 10 warm requests, N=1 closed loop, same prompt-tier/scenario mix as the ramp) before the first λ step, or reuses `--baseline-run DIR`. Baseline records stay in the run dir under `baseline/` and are referenced in the manifest.

### 7.4 Resource, engine internals, stability

- **1 Hz telemetry:** GPU util %, VRAM used (process/total), SM clock, power W, temperature; host RAM/CPU (and engine process RSS when launched); sampled from NVML (fallback `nvidia-smi`) + `psutil`.
- **Engine `/metrics` adapters** (missing metrics ignored and recorded): vLLM (`num_requests_running/waiting`, `gpu_cache_usage_perc`, `num_preemptions_total`, `prefix_cache_queries/hits`, `request_queue_time`, `request_prefill_time`, `request_decode_time`, `time_to_first_token`, `inter_token_latency`, `e2e_request_latency`, prompt/generation token histograms); SGLang (running/waiting, token/cache usage, queue time, throughput — exact names pinned during implementation); llama-server (`/slots`); OVMS (`/metrics`); `none` fallback.
- **Derived:** peak/initial VRAM, VRAM delta, energy per request (J), RSS slope MB/h, error taxonomy counts (timeout, HTTP error, reset, empty, invalid JSON, truncated, frame-order fail, repetition loop, context overflow), hang count (no SSE bytes for N s → client timeout).
- **Quiet GPU guard:** 2 s idle sample before each cell (util + memory + other compute apps). If contended: mark `gpu_contended: true`, warn; `--allow-contended` required on shared tiers. Results carry the flag.
- **Reconciliation check:** client E2E vs server queue+prefill+decode+network; large unexplained gap flags missing usage/incorrect instrumentation.
- **Little's law sanity check:** avg in-flight ≈ achieved λ × mean E2E.

## 8. Load scenarios

| Suite | Command | Definition |
|---|---|---|
| Calibration | `calibrate` | Text-tier token calibration per model (§5.1) |
| Gates / smoke | `smoke` | Suite-1 gates (§10) + fixed probes + cutoffs (Shape A > 30 s or Shape C > 2 min ⇒ disqualified live) |
| Closed-loop latency | `latency` | N=1, warm-up discarded, measured run per shape; cold start optional |
| Closed-loop sweep | `sweep` | Concurrency grids per §6.1; closed-loop workers (next request immediately on completion) |
| L1 Poisson ramp | `ramp` | Open-loop Shape A, mixed tiers + 8 scenarios; GPU λ ∈ 0.5→1→2→4→6→8→12→16→24 req/s; CPU 0.05→0.5; 60–90 s/step; auto-stop per §6.2; Poisson arrivals via seeded exponential gaps |
| L2 alarm storm | `storm` | Baseline λ → 25–50 alarms within 3–5 s → baseline; peak p99, recovery time, peak backlog, error/crash count |
| L3 mixed HOL | `mixed` | Continuous Shape A stream + periodic Shape C-video / C-images; interference ratio |
| Variants | `--variant key=value` / `--launch-arg` | `schema=on|off`, `visual_format=...`, engine flag A/B (prefix caching, chunked prefill, FP8 KV, quant) |
| Soak | `soak` | Hours-long mixed loop at fixed load; drift/leak/hang/error report; optional MTP-on variant later |

Open-loop requirements: precomputed seeded arrival schedule, monotonic deadline scheduler, per-request scheduling-lag log, max in-flight guard (abort cell as client-overloaded), auto-stop evaluated on rolling windows after each step.

## 9. Architecture

### 9.1 Layout

```text
ai-serving/
├── pyproject.toml / uv.lock
├── README.md
├── BENCHMARK_PLAN.md                      # original input plan (kept)
├── docs/superpowers/specs/2026-12-24-vlm-serving-benchmark-design.md
├── run_bench.py                           # thin CLI wrapper
├── bench/
│   ├── cli.py            # argparse subcommands, global flags, run orchestration
│   ├── profile.py        # dataclasses + YAML load/validate; SLO/threshold/weights access
│   ├── textgen.py        # deterministic corpus, prefix/suffix renderer, filler scaling, calibration cache
│   ├── payloads.py       # procedural frames/crops/mp4, code drawing, RAM pool, pool stats
│   ├── simulate.py       # alarm scenarios, request-spec generation, schedules (Poisson, storm, mixed)
│   ├── client.py         # async OpenAI-compatible SSE client; timing + usage + response parsing
│   ├── loadgen.py        # closed-loop workers, open-loop scheduler, auto-stop, warmups
│   ├── telemetry.py      # 1 Hz nvidia-smi/NVML + psutil samplers
│   ├── adapters.py       # engine /metrics parsers (vllm, sglang, llama-server, ovms, none)
│   ├── servers.py        # optional launch lifecycle: start, health-wait, cold start, stop, logs
│   ├── gates.py          # frame-code order, JSON schema/validity, token parity, cache leak, ? probe
│   ├── results.py        # run manifest, JSONL writers, summary aggregation, percentile helpers
│   ├── report.py         # markdown scorecard, curves CSV, optional plots, tier ranking
│   └── mock_server.py    # dev-only mock SSE server
├── profiles/
│   ├── iris.yaml
│   └── calibrations/<model-slug>.json
├── engines/
│   ├── vllm.yaml  sglang.yaml  llama-server.yaml  ollama.yaml  ovms.yaml  generic.yaml
├── tests/
└── results/              # gitignored; one dir per run + report outputs
```

Module dependency direction: `cli → {profile, simulate, loadgen, gates, telemetry, results, report, servers}`; `loadgen → {client, payloads, simulate, telemetry}`; `client` depends only on `profile` dataclasses + `httpx`; `gates` pure functions on request-spec + response record; `report`/`results` pure on files.

### 9.2 Client details

- `httpx.AsyncClient`, HTTP/1.1 keep-alive, timeout per shape; retries disabled (measure first failure honestly).
- Always stores `t_sched`, `t_prep`, `t_send`, chunk timeline `[(t, content_chars, reasoning_chars, chunk_tokens_est)]` (or compact ITL samples), `t_last_token`, `t_end`, usage dict, finish reason, HTTP status, error class, raw text excerpt (truncated for JSONL, e.g. first 2 KB), parsed JSON / gate facts.
- Token counts per chunk: chunk timestamps are raw; ITL normalized by distributing the chunk's token count (estimated via `usage.completion_tokens` share of total content+reasoning chars, min 1) across the chunk gap. Reasoning deltas counted as tokens; `content` separately for TTFC.
- Missing `usage` (capability `stream_usage: false`): omit `stream_options`, mark `usage_missing`, use streamed chunk counts for token metrics and flag them as estimates.
- Non-streaming cross-check mode (`--no-stream`) available for Shape A subset: records only E2E; confirms streaming instrumentation does not distort server E2E.
- Response validation happens in `gates.py` after timing; it never blocks/fails the timed request.

### 9.3 Engine profiles and capabilities (`engines/*.yaml`)

Fields: `name`, `display_name`, `default_model`, `base_url`, `health_url`, `metrics_url`, `metrics_adapter`, `capabilities` (`stream_usage`, `video_url`, `json_schema`, `extra_body`), `launch` (`argv` template with `{model}`, `{port}`, `{base_url}` placeholders, `env`, `cwd`, `ready_timeout_s`, `log_file`), commented recommended launch flags per the serving doc (e.g. vLLM `--max-num-batched-tokens 8192`, pixel caps; SGLang `--mm-feature-config`; llama-server context/slots; OVMS single-request note).

- Capability misses are recorded, not hidden: e.g. `video_url: false` ⇒ C-video marked `unsupported` for that engine (gate says capability unsupported; speed numbers for that shape absent); `json_schema: false` ⇒ `response_format` omitted and schema variant marked unsupported. Silent misbehavior is caught by gates (e.g. frame drops, ignored schema → invalid JSON).
- Launch is optional. Without `--launch`, the operator starts the server; cold-start metrics are null. With `--launch`, harness starts subprocess, polls health, records load/ready time, and terminates the process group on exit (including on error).
- Model/port/flag overrides via CLI (`--model`, `--base-url`, `--launch-arg`, `--env`).

### 9.4 CLI (`run_bench.py`)

Subcommands: `calibrate | pack | smoke | latency | sweep | ramp | storm | mixed | soak | report | mock-server`.

Common flags: `--engine <name|path>` (or `--base-url` directly), `--base-url`, `--model`, `--profile profiles/iris.yaml`, `--out results/<name>`, `--seed 1234`, `--shapes A,C-images`, `--concurrency`, `--warmup`, `--requests`, `--duration`, `--timeout`, `--no-stream`, `--skip-telemetry`, `--launch/--no-launch`, `--launch-arg` (repeatable), `--allow-contended`, `--variant key=value` (repeatable), `--calibration <path>`, `--pool-budget-mb 1024`, `--baseline-run <dir>`, `--baseline-seconds`.
Ramp/storm/mixed flags: `--rates`, `--step-seconds`, `--baseline-rps`, `--burst-count`, `--burst-window`, `--heavy-shape`, `--heavy-every`.
Soak flags: `--hours`, `--mix`, `--concurrency`, `--max-errors`.

Examples:
```bash
uv run run_bench.py mock-server --port 9999                     # dev
uv run run_bench.py pack --dump pack_preview                    # dev, no server
uv run run_bench.py calibrate --engine vllm --base-url http://127.0.0.1:8000/v1 --model google/gemma-4-12B-it
uv run run_bench.py smoke    --engine vllm --base-url ... --model ... --gate-calls 50
uv run run_bench.py sweep    --engine vllm --base-url ... --model ... --shapes A,C-images --concurrency 1,4,8,16
uv run run_bench.py ramp     --engine vllm --base-url ... --model ... --shape A --rates 0.5,1,2,4,6,8,12,16,24 --step-seconds 75
uv run run_bench.py report   results/2026-12-24_.../
```

Exit codes: 0 success, 1 runtime error, 2 gate failure / auto-stop disqualification (so multi-engine scripts can see it).

### 9.5 Results artifacts

Per run dir `results/<UTC timestamp>_<engine>_<model-slug>_<command>/`:
- `manifest.json`: pack git sha, Python/dep versions, profile path+sha256, calibration, engine profile, resolved flags, base_url, model, seed, host, GPU name/driver/VRAM (via nvidia-smi/NVML), quiet-GPU baseline, pool stats, timestamps, command line.
- `requests.jsonl`: one row per request: ids, shape, scenario, tier, scheduled/send/first-token/first-content/last/end monotonic timestamps or derived metrics, usage, finish_reason, http status, error class, `valid`, `sla_met`, gate results, text excerpt, ITL summary (p50/p95/p99/max/no_stall_count), `censored: bool`, `prep_ms`.
- `telemetry.jsonl`: 1 Hz rows (`t`, gpu util/mem/power/temp/clock, host ram/cpu, engine metrics dict, in-flight/queue).
- `summary.json`: per cell (shape × N/λ step): counts, percentiles for all latency metrics, throughput, goodput, resources, engine-internal aggregates, gate/error breakdown, flags (contended, client_overloaded, auto_stopped, usage_missing, unsupported_capability).
- `report.md` (+ `summary.csv`, `curves.csv`, optional `*.png`): generated by `report` over one or more run dirs.

### 9.6 Report

- **Gates table:** pass/fail/disqualified per engine×model with failure counts.
- **Closed-loop tables:** per shape × N: TTFT, TTFC, TPOT, ITL p95/max-stall, E2E p50/p95/p99, decode/prefill tok/s, aggregate tok/s, valid req/s, goodput, error %, VRAM peak, RSS peak, scheduling lag.
- **Ramp curves:** table per λ step + knee bracket + MSG + overload behavior + degradation root cause from telemetry (queue growth, KV%, preemptions, VRAM, encoder).
- **Storm / mixed / variants / soak** sections as applicable.
- **Tier scorecard:** engines passing gates and SLOs per shape, ranked by weighted goodput (profile weights, overridable in report command); engines failing a gate or missing a required capability are listed with the reason; no automatic "winner" claim beyond the table.
- Curves CSV always; PNG plots only if matplotlib installed.

## 10. Correctness gates (`smoke`; also embedded statuses per timed run)

1. **Token parity:** per-tier prompt tokens within ±5 % of calibration target; same-model prompt tokens within 5 % across engines; report raw values per shape.
2. **Frame integrity:** dedicated probes — 16 concurrent single-image requests (mixed codes) + 10-frame C-images + 10-frame C-video (and C-images-video) → parse `frame_codes` from response and classify each response:
   - `pass`: returned codes equal the expected ordered list exactly.
   - `fail` (engine fault): every returned code belongs to the request's expected set but the list is not the exact full ordered list — a proper in-order subsequence (dropped frames), out-of-order (swap), duplicates, or a code from an earlier request of the same cell (stale cache leak; also fails gate 4).
   - `inconclusive: code_unreadable`: field missing/unparseable, or any returned code is not in the request's expected set. Not a pass and not an engine fault: the engine/model is marked `frame_gate_inconclusive`, its speed numbers stay uncertified by this gate, and the report says why (OCR limit of the model, e.g. very small or heavily quantized). Applies to JSON shapes that carry `frame_codes`; plain-text shapes are covered by validity rules instead.
   Gate 2 passes only with zero `fail` responses and at least one `pass` per probe; all-inconclusive ⇒ inconclusive.
3. **JSON validity:** over `--gate-calls N` (smoke default 20 per schema shape; `--gate-calls 2000` available): schema-valid rate ≥ 99.9 %; counts for invalid, empty, truncated (`finish_reason=length`), markdown-fenced/prose, self-contradicting (e.g. `verdict` vs `person_count` inconsistency), repetition loop (degenerate suffix detector).
4. **Cache leakage:** same prefix + new image code ⇒ response must echo the new code (stale echo = fail). Exercised by the frame-integrity probes and a dedicated pair.
5. **`?` bug probe (report-only, Qwen2.5-VL):** requests at 640×360 and 1024×484; flag runs of `?` and next-request recovery.
6. **Quiet GPU:** telemetry baseline; `gpu_contended` flag and warning.
7. **Cutoffs:** Shape A > 30 s or Shape C > 120 s in smoke ⇒ disqualified live candidate (Bucket B behavior), recorded with failure reason.

A failed gate disqualifies speed numbers: the report marks the engine/model disqualified and `smoke` exits non-zero. Gate implementations are pure functions over recorded responses and are unit-tested against fixtures.

## 11. Testing strategy (no GPU needed)

- **Unit:** profile validation; textgen determinism & calibration math; payload resolutions/unique bytes/JPEG-size bands/code geometry/mp4 frame count & fps; simulate schedule determinism (Poisson counts, storm timing); client timing math with synthetic SSE chunk timelines (TTFT/TTFC/TPOT/ITL/max-stall/timeout censoring/usage-missing fallback); gate classifiers (valid/invalid/truncated/repetition/self-contradicting, code order/swaps/missing); adapters parsing fixture metric texts; loadgen auto-stop/knee logic on simulated results; report aggregation on golden JSONL.
- **Integration:** stdlib mock SSE server (OpenAI-compatible `/v1/chat/completions`, `/health`, optional `/metrics`) emits scripted token delays and scripted responses (valid/invalid JSON, frame codes); CLI `smoke`/`latency`/`report` run end-to-end against it; telemetry gracefully no-GPU on dev machine.
- **Manual dev check:** `pack --dump` inspect sample frames/mp4/prompts; `mock-server` + `sweep` smoke.
- Real-engine validation happens only on the Ubuntu 5090 host (Stage 0 dry-run).

## 12. Build order

1. Scaffold (`pyproject`, package, CLI skeleton), profile schema + `iris.yaml`, textgen + calibration, payloads + pool.
2. Client + gates + mock server + their tests.
3. Results/summary + closed-loop loadgen (`latency`, `sweep`) + report v1.
4. Open-loop loadgen (`ramp`, `storm`, `mixed`), telemetry, adapters, engine YAMLs, optional launcher, soak.
5. Report polish (curves, scorecard), README with dev + Ubuntu run recipes, full test pass.

Each step tests first where the behaviour is non-trivial; pure logic and CLI verified before handoff. Deliverable at end: working harness in `ai-serving` passing tests on the dev box, ready for the Stage-0 dry run on the Ubuntu RTX 5090 host.

## 13. Left to the builder

- Exact wording of the synthetic instruction corpus and filler sentences (must read like plausible surveillance rules and hit tier budgets through calibration).
- Exact JSON schema properties/types/enums sized to compact/detailed/arbiter token targets; strict-mode compatibility.
- Concrete scene-rendering tuning to hit JPEG byte bands; seven-segment code layout and legibility for typical VLMs.
- Exact SGLang/llama-server/OVMS metric names and capability defaults for the installed versions at run time; launch argv templates per host.
- Exact percentile method (numpy linear interpolation) and report table formatting.
- Extra flags and dev ergonomics that don't change the described behaviour.

## 14. Open items for humans (non-blocking)

- E/F/G deadlines and CPU-tier SLA defaults are provisional until confirmed.
- Whether Ollama/OVMS appear in the first ranking round or only as controls (harness supports all; engine YAMLs authored for all).
- Semantic accuracy evaluation will need a separate labelled pack later; not this design.
