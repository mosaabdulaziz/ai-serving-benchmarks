# VLM Serving-Tool Benchmark & Load-Test Plan

**Status:** Plan settled — no code or installs executed yet.  
**Scope:** Serving-tool comparison and open-loop load/degradation testing on two fixed models (`gemma-4-12B-it` and `Qwen3.5-4B`). Model-architecture exploration and accuracy benchmarking on the labelled alarm windows are deferred to a later phase once the winning serving tool is selected.  
**Target Machine:** Ubuntu host with **RTX 5090 (32 GB VRAM)** and **Core i9-14900K** (CPU tests included where feasible).

---

## 1. Goals

1. Compare serving tools (`vLLM`, `SGLang`, `llama-server`, `Ollama`, and `OpenVINO Model Server` on CPU) on **TTFT, TPOT, ITL, E2E latency, throughput, resource usage, and multimodal/schema overhead**.
2. Run **open-loop load tests** simulating crowded alarm events to measure:
   - How p50, p95, and p99 latencies shift with arrival rate (RPS).
   - Each serving tool's **knee RPS**, **max sustainable goodput**, and **degradation/failure conditions** (queueing, KV-cache exhaustion, preemption, decode stalls, OOM, timeouts, invalid JSON).
3. Test **diverse prompt sizes, alarm scenarios, and image/video shapes** so all load-bearing cases are covered.
4. Select the best serving tool for our workload before moving on to benchmarking additional models.

---

## 2. Target Models & Engines (Disk-Safe Execution Order)

Testing these two models covers both hardware regimes on a 32 GB GPU:
- **`google/gemma-4-12B-it`** (already in Hugging Face cache, ~23.9 GB BF16): **memory-constrained** regime (~6–8 GB left for KV cache and vision activations — stresses KV eviction, preemption, and OOM behavior).
- **`Qwen3.5-4B`** (to download): **compute/scheduler-bound** regime (~22–26 GB free — exposes raw batching, continuous-scheduling, and high-RPS ceilings).

| Stage | Serving Tool(s) | Models / Formats | Mode | Disk / Prerequisites |
|---|---|---|---|---|
| **Stage 0 (Dry-run)** | `vLLM 0.30.0` *(already present)* | `gemma-4-12B-it` BF16 *(already cached)* | GPU | **0 GB download** — validates harness, metrics, and gating checks |
| **Stage 1** | `llama-server` (`v1.2.0`), `Ollama 0.40.22`, `OpenVINO Model Server 2026.5.1` | `Qwen3.5-4B` (GGUF `Q4_K_M` 3.4 GB + OVMS `INT4` 3.55 GB)<br>`gemma-4-12B-it` (GGUF `QAT Q4_0` 7.2 GB) | GPU + CPU | Fits in 50 GB free today (~31 GB used, ~19 GB reserve) |
| **Stage 2** | `vLLM 0.35.0` *(fallback: `0.34.0` if driver `580.105` hits CUDA 13.2 issues)* | `gemma-4-12B-it` BF16 (cached)<br>`Qwen3.5-4B` FP8 (`RedHatAI/Qwen3.5-4B-FP8-dynamic`, 8.0 GB) | GPU | Requires removing `vLLM 0.30.0` (21.6 GB) and Stage 1 artifacts first |
| **Stage 3** | `SGLang 1.0.0` | Exact same Safetensors weights as Stage 2 | GPU | Remove `vLLM 0.35.0` first; direct apples-to-apples comparison vs vLLM |

**Format fairness:**
- `vLLM` vs `SGLang` run on identical Safetensors weights.
- `llama-server` vs `Ollama` run on identical GGUF weights.
- Cross-engine comparisons explicitly label the weight format.

---

## 3. Metrics Matrix

All timing metrics are collected per request via streaming SSE (`stream=True`) and reported at **p50 / p95 / p99** (plus mean):

| Category | Metrics | Purpose |
|---|---|---|
| **Latency** | **TTFT** (Time to First Token, ms)<br>**TPOT** (Time Per Output Token, ms/tok)<br>**ITL** (Inter-Token Latency, ms — p50/p95/p99 & max stall)<br>**E2E Latency** (total request time, s) | Separates vision encoding + prefill (TTFT) from decode bandwidth (TPOT). ITL tail spikes reveal chunked-prefill or scheduling stalls mid-decode. |
| **Throughput** | **Output tok/s** (aggregate & per-request)<br>**Input / Prefill tok/s** (prompt + vision tokens / TTFT)<br>**Req/s & Goodput** (valid-JSON req/s within SLA) | Captures continuous-batching efficiency under load. |
| **Engine Internals** *(via `/metrics` where exposed)* | **Queue wait time** vs **execution time**<br>**Prefix-cache hit rate** (static system prompt reused, images unique)<br>**KV-cache utilization %** & preemption count | Attributes slow TTFT to queueing, vision encoding, or prefill; verifies whether prefix caching works with multi-image payloads. |
| **Multimodal & Schema Overhead** | **10-frame `video_url` vs 10 `image_url`** latency delta<br>**JSON schema ON vs OFF** TPOT & E2E overhead (%) | Isolates guided-decoding cost (XGrammar / GBNF) and video-decoding overhead per engine. |
| **Resource & Stability** | **Peak VRAM** (weights + KV + activations), **GPU SM util %**, power & temperature<br>**Host RAM / CPU drift** across runs (catches leaks such as OVMS `#4936`)<br>**Server cold-start / model-load time** | Determines headroom for co-located services and catches memory leaks or thermal throttling. |
| **Load & Degradation** | **Knee RPS** (where p95/p99 bends upward)<br>**Max Sustainable Goodput (RPS)**<br>**Queue drain / recovery time** after burst<br>**Client scheduling lag** (`actual_send - scheduled_send`) | Identifies exact arrival rate and conditions where each tool degrades or fails, and proves the client is not the bottleneck. |

---

## 4. Prompts, Alarm Content & Workload Shapes

Every timed request draws from a **pre-generated in-RAM pool of unique textured frames** (or real frames loaded from a folder) so neither disk I/O nor image-cache reuse skews results.

### 4.1 Prompt-Size Tiers
Each prompt combines a **static system prefix** (realistic for prefix-cache testing) with a **dynamic per-alarm suffix** (camera ID, timestamp, zone rules, detection metadata):
- **Short (~400 text tokens):** minimal binary alarm check.
- **Medium (~1,400 total tokens with 1 image):** matches production alarm validator.
- **Long (~4,000 text tokens):** matches IRIS app full system prompt + multi-zone rules.

### 4.2 Diverse Alarm Event Scenarios
1. Perimeter intrusion (single person)
2. Crowded scene (multiple people)
3. Loitering
4. Tailgating
5. Vehicle in restricted zone
6. Partially occluded person
7. Low-light / night noise
8. False-alarm triggers (pet / shadow / foliage)

### 4.3 Output Schemas (plus Schema OFF A/B)
- **Compact verdict JSON (~85 tokens):** `verdict`, `confidence`, `person_count`, `frame_codes`, `reason`.
- **Detailed incident JSON (~350–500 tokens):** `verdict`, `objects[]`, `zone_violations[]`, `timeline`, `summary`.

### 4.4 Workload Shapes

| Shape | Stands For | Images / Video | Prompt Tier | Output Schema | Concurrency (Closed-Loop) |
|---|---|---|---|---|---|
| **A** | Alarm validator | 1 frame (`768×432`) | Short / Medium / Long mix | Compact JSON (~85 tok) | GPU: `1, 4, 8, 16` · CPU: `1, 2` |
| **B** | Vehicle arbiter | 6 crops (`384×384`) | Medium | Detailed JSON (up to 400 tok) | GPU: `1, 4, 8, 16` · CPU: `1, 2` |
| **C-video** | IRIS app (default) | 10 frames (`1280×720`) as 1 mp4 (`video_url`) | Long | Detailed JSON (up to 512 tok) | GPU: `1, 4` · CPU: `1` |
| **C-images** | IRIS app (`vlm` preset style) | Same 10 frames as `image_url` sequence | Long | Detailed JSON (up to 512 tok) | GPU: `1, 4` · CPU: `1` |
| **D** | IRIS app chat / search | 16 and 50 frames (`1280×720`) | Long | Detailed JSON (up to 600 tok) | `1` *(where context fits)* |
| **E** | Hazard annotation | 1 high-res frame (`1600×900`) | Medium | Detailed JSON | GPU: `1, 4` · CPU: `1` |

---

## 5. Benchmark Suites

### Suite 1 — Pre-Timing Correctness Gates
Before any engine's speed numbers count, verify:
1. **Token-count parity (±5%)** across engines for the same model and resolution (catches silent resizing such as Ollama's 1,024-token floor or dropped video frames).
2. **All frames seen & no swaps** — draw a unique code on every frame; test at concurrency 16 and in 10-frame image/video sequences.
3. **Valid JSON rate (≥99.9%)** — track invalid, empty, and self-contradicting answers separately.
4. **`"?"` bug probe** — include `640×360` and `1024×484` images and verify recovery on the next normal image.
5. **No image-cache reuse** — every timed request uses unique images; only the system prompt repeats.
6. **Quiet GPU guard** — record `nvidia-smi` before and during runs; flag/discard any run with competing GPU activity.

### Suite 2 — Closed-Loop Latency & Concurrency Sweep
- Run Shapes **A–E** across the concurrency levels in Section 4.4.
- Run **JSON Schema ON vs OFF** A/B on Shape A to isolate grammar overhead.
- Run **video_url vs image_url** delta on Shape C.

### Suite 3 — Open-Loop Crowded Alarm Load & Degradation Tests
- **L1 — Stepped Poisson RPS Ramp:**
  - Send Shape A alarm requests with mixed prompt sizes and alarm scenarios using open-loop Poisson arrivals.
  - **GPU ramp:** `0.5 → 1 → 2 → 4 → 6 → 8 → 12 → 16 → 24 → ... req/s` (60–90 s per step).
  - **CPU ramp:** `0.05 → 0.1 → 0.2 → 0.5 req/s` (60–90 s per step).
  - Auto-stops on saturation/degradation and reports **Knee RPS**, **Max Sustainable Goodput**, and **p50/p95/p99 vs. RPS curves**.
- **L2 — Alarm Storm Burst & Recovery:**
  - Steady low baseline → sudden burst (`25–50` alarms within 3–5 s) → return to baseline.
  - Measures peak p99 spike, **queue drain / recovery time**, and crash/OOM resilience.
- **L3 — Mixed-Traffic Head-of-Line Blocking:**
  - Continuous Shape A alarm stream while periodic 10-frame Shape C requests arrive on the same server.
  - Measures whether heavy multi-frame prefills stall concurrent alarm p95/p99.

---

## 6. Operating Thresholds & Auto-Stop Cutoffs

| Mode | Metric | Threshold |
|---|---|---|
| **GPU Alarm SLA** | E2E latency | `p50 ≤ 1.5 s`, `p95 ≤ 3.0 s`, `p99 ≤ 5.0 s` |
| **GPU Degradation Flag** | Latency drift | `p95 > 3.0 s` or `p50` drifts `> 25%` above `C=1` baseline |
| **GPU Ramp Hard Stop** | Saturation / failure | `p99 > 15 s`, `completed_valid_rps < 0.85 × target_rps`, `error_rate > 2%`, or request timeout (`30 s` Shape A / `60 s` Shape C) |
| **CPU Hard Stop** | Saturation / failure | Request timeout (`120 s`), `error_rate > 2%`, or monotonically growing queue backlog |

Synchronized 1 Hz telemetry is logged during every run: `nvidia-smi` (VRAM, SM%, power, temp), `psutil` (host RAM, CPU%), engine `/metrics` (waiting/running requests, KV cache %, preemptions, prefix-cache hit rate), and client scheduling lag.

---

## 7. Planned Harness Structure (To Build Next)

```text
ai-serving/
├── BENCHMARK_PLAN.md      # This plan
├── run_bench.py           # Single-command CLI entrypoint
├── bench/
│   ├── payloads.py        # Synthetic textured frames/mp4 + real-frame loader, prompts, scenarios, schemas
│   ├── client.py          # Async streaming OpenAI-compatible client (TTFT, TPOT, ITL, E2E, JSON check)
│   ├── telemetry.py       # 1 Hz sampler for nvidia-smi, psutil, and server /metrics
│   ├── checks.py          # Suite 1 gating checks (frame codes, token parity, "?" probe, JSON rate)
│   ├── loadgen.py         # Suite 2 closed-loop sweep + Suite 3 open-loop L1/L2/L3 runners
│   └── report.py          # Aggregates JSONL logs into Markdown tables, degradation summary, and plots
└── configs/               # Docker launch scripts for vLLM, SGLang, llama-server, Ollama, and OVMS
```

---

## 8. Execution & Deliverables

1. Write the benchmark harness and Docker launch configs in `ai-serving/`.
2. Dry-run **Stage 0** (`vLLM 0.30.0` + `gemma-4-12B-it`) on the Ubuntu RTX 5090 host to validate instrumentation.
3. Run **Stages 1–3** (GPU and CPU where applicable) following the disk-safe order.
4. Generate the **results table**, **p50/p95/p99 vs. RPS curves**, and **degradation root-cause summary**.
5. Select the winning serving tool and draft follow-up tasks (including migrating to Phase 2: model-architecture benchmarking and labelled-window accuracy checks).
