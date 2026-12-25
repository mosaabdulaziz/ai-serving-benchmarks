"""Command-line interface and suite orchestration."""

import argparse
import asyncio
import base64
import dataclasses
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from bench.client import StreamClient
from bench.gates import evaluate as evaluate_gate
from bench.loadgen import (
    auto_stop_check,
    knee_bracket,
    run_closed_loop,
    run_open_loop,
)
from bench.payloads import PayloadPool, make_frame, make_video
from bench.profile import WorkloadProfile, load_profile
from bench.report import render_report
from bench.results import (
    CellRun,
    append_jsonl,
    derived_metrics,
    percentile,
    summarize_cell,
    write_manifest,
)
from bench.servers import EngineProfile, ServerHandle, load_engine
from bench.simulate import (
    gen_requests,
    mixed_schedule,
    poisson_schedule,
    storm_schedule,
)
from bench.telemetry import (
    EngineMetricsSampler,
    GpuSampler,
    HostSampler,
    quiet_gpu_check,
    sample_loop,
)
from bench.textgen import (
    Calibration,
    FILLER_SENTENCES,
    INSTRUCTION_BANK,
    load_calibration,
    render_system_prompt,
    save_calibration,
)
from bench.types import (
    GateOutcome,
    PreparedPayload,
    RequestResult,
    RequestSpec,
    frame_codes_for_request,
)

_DEFAULT_PROFILE = "profiles/iris.yaml"
_DEFAULT_SEED = 1234
_DEFAULT_CAPABILITIES = {
    "stream_usage": True,
    "video_url": True,
    "json_schema": True,
    "extra_body": True,
}
_QUESTION_MARK_SIZES = ((640, 360), (1024, 484))
_QUESTION_RUNS_RE = re.compile(r"\?{2,}")
_SMOKE_CUTOFF_A_S = 30.0
_SMOKE_CUTOFF_C_S = 120.0
_DEFAULT_SCRIPT_RECIPES = [
    {
        "kind": "frame_codes",
        "echo": "exact",
        "usage": {"prompt_tokens": 400, "completion_tokens": 12},
        "include_usage": True,
        "finish_reason": "stop",
    }
]


def _rewrite_launch_args(argv: list[str]) -> list[str]:
    rewritten: list[str] = []
    index = 0
    while index < len(argv):
        token = argv[index]
        if token != "--launch-arg":
            rewritten.append(token)
            index += 1
            continue
        if index + 1 >= len(argv) or not argv[index + 1].startswith("-"):
            rewritten.append(token)
            index += 1
            continue
        rewritten.append(f"--launch-arg={argv[index + 1]}")
        index += 2
        if index < len(argv) and not argv[index].startswith("-"):
            rewritten.append(f"--launch-arg={argv[index]}")
            index += 1
    return rewritten


class _BenchParser(argparse.ArgumentParser):
    def parse_args(self, args=None, namespace=None):
        if args is None:
            args = sys.argv[1:]
        return super().parse_args(_rewrite_launch_args(list(args)), namespace)

    def parse_known_args(self, args=None, namespace=None):
        if args is None:
            args = sys.argv[1:]
        return super().parse_known_args(_rewrite_launch_args(list(args)), namespace)


class _KVAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        target = getattr(namespace, self.dest, None)
        if target is None:
            target = {}
        key, separator, value = values.partition("=")
        if not separator or not key:
            parser.error(f"{option_string} expects key=value, got {values!r}")
        target[key] = value
        setattr(namespace, self.dest, target)


def _csv_list(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


def _csv_ints(raw: str) -> list[int]:
    return [int(part) for part in raw.split(",") if part.strip()]


def _csv_floats(raw: str) -> list[float]:
    return [float(part) for part in raw.split(",") if part.strip()]


def _add_server_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--engine", default=None, help="engine name (engines/<name>.yaml) or path")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible base URL")
    parser.add_argument("--model", default=None, help="model name (default: engine default_model)")
    parser.add_argument("--profile", default=_DEFAULT_PROFILE, help="workload profile path")
    parser.add_argument("--out", default=None, help="run directory (default: results/<timestamp>_<engine>_<model>_<command>)")
    parser.add_argument("--seed", type=int, default=_DEFAULT_SEED, help="deterministic seed")
    parser.add_argument("--no-stream", action="store_true", help="record-only non-streaming cross-check mode")
    parser.add_argument("--skip-telemetry", action="store_true", help="disable 1 Hz telemetry sampling")
    parser.add_argument("--launch", dest="launch", action="store_true", default=False, help="start the engine via its launch template")
    parser.add_argument("--no-launch", dest="launch", action="store_false", help="do not start the engine (default)")
    parser.add_argument("--launch-arg", dest="launch_args", action="append", default=None, help="extra launch argv entry (repeatable)")
    parser.add_argument("--allow-contended", action="store_true", help="proceed even when the quiet-GPU check flags contention")
    parser.add_argument("--variant", dest="variants", action=_KVAction, default=None, help="variant key=value (repeatable)")
    parser.add_argument("--calibration", default=None, help="calibration JSON path recorded in the manifest")
    parser.add_argument("--pool-budget-mb", type=int, default=1024, help="payload pool RAM budget in MB")
    parser.add_argument("--timeout", type=float, default=None, help="override the per-request timeout")
    parser.add_argument("--duration", type=float, default=None, help="open-loop duration seconds where applicable")


def build_parser() -> argparse.ArgumentParser:
    parser = _BenchParser(
        prog="run_bench.py",
        description="Standalone VLM serving benchmark pack.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="re-raise handler exceptions instead of printing them",
    )
    subcommands = parser.add_subparsers(dest="command", required=True)

    calibrate = subcommands.add_parser(
        "calibrate", help="measure per-tier prompt tokens and save a calibration"
    )
    _add_server_flags(calibrate)

    pack = subcommands.add_parser(
        "pack", help="write sample frames, mp4 and rendered prompts"
    )
    pack.add_argument("--dump", required=True, help="directory to write the pack preview into")
    pack.add_argument("--profile", default=_DEFAULT_PROFILE, help="workload profile path")
    pack.add_argument("--seed", type=int, default=_DEFAULT_SEED, help="payload seed")

    smoke = subcommands.add_parser("smoke", help="run correctness gate probes")
    _add_server_flags(smoke)
    smoke.add_argument("--gate-calls", type=int, default=20, help="gate probes per schema shape")
    smoke.add_argument("--shapes", type=_csv_list, default=None, help="CSV of shapes to probe (default: frame-code shapes)")

    latency = subcommands.add_parser("latency", help="closed-loop N=1 latency per shape")
    _add_server_flags(latency)
    latency.add_argument("--shapes", type=_csv_list, default=None, help="CSV of shapes (default: all)")
    latency.add_argument("--requests", type=int, default=16, help="measured requests per shape")
    latency.add_argument("--warmup", type=int, default=2, help="warmup requests discarded")

    sweep = subcommands.add_parser("sweep", help="closed-loop concurrency sweep")
    _add_server_flags(sweep)
    sweep.add_argument("--shapes", type=_csv_list, default=None, help="CSV of shapes (default: all)")
    sweep.add_argument("--concurrency", type=_csv_ints, default=None, help="CSV of worker counts (default: profile grid)")
    sweep.add_argument("--requests", type=int, default=16, help="measured requests per cell")
    sweep.add_argument("--warmup", type=int, default=2, help="warmup requests discarded")

    ramp = subcommands.add_parser("ramp", help="open-loop Poisson ramp with auto-stop")
    _add_server_flags(ramp)
    ramp.add_argument("--shape", default="A", help="shape to ramp (default: A)")
    ramp.add_argument("--rates", type=_csv_floats, default=None, help="CSV of req/s steps (default: profile ramp rates)")
    ramp.add_argument("--step-seconds", type=float, default=60.0, help="duration of each rate step")
    ramp.add_argument("--baseline-run", default=None, help="run dir to use as the baseline instead of probing")
    ramp.add_argument("--baseline-seconds", type=float, default=None, help="duration-bounded N=1 baseline phase")

    storm = subcommands.add_parser("storm", help="alarm storm burst over baseline load")
    _add_server_flags(storm)
    storm.add_argument("--shape", default="A", help="storm shape (default: A)")
    storm.add_argument("--baseline-rps", type=float, default=None, help="baseline req/s under the burst (default: 1.0)")
    storm.add_argument("--burst-count", type=int, default=None, help="alarms in the burst (default: profile)")
    storm.add_argument("--burst-window", type=float, default=None, help="burst window seconds (default: profile)")

    mixed = subcommands.add_parser("mixed", help="continuous A plus periodic heavy shape")
    _add_server_flags(mixed)
    mixed.add_argument("--rates", type=_csv_floats, default=None, help="CSV; first value is the A-stream rate")
    mixed.add_argument("--heavy-shape", default=None, help="heavy shape (default: profile)")
    mixed.add_argument("--heavy-every", type=float, default=None, help="heavy-shape period seconds (default: profile)")
    mixed.add_argument("--baseline-run", default=None, help="run dir to use as Shape A baseline instead of probing")
    mixed.add_argument("--baseline-seconds", type=float, default=None, help="duration-bounded Shape A baseline phase")

    soak = subcommands.add_parser("soak", help="duration-bounded mixed soak with drift report")
    _add_server_flags(soak)
    soak.add_argument("--hours", type=float, default=1.0, help="soak duration in hours")
    soak.add_argument("--mix", default=None, help="heavy mix as shape:heavy_every_s, e.g. C-images:10")
    soak.add_argument("--concurrency", type=_csv_ints, default=None, help="first value caps max in-flight requests")
    soak.add_argument("--max-errors", type=int, default=1000, help="error count that disqualifies the soak")
    soak.add_argument("--rates", type=_csv_floats, default=None, help="CSV; first value is the A-stream rate")
    soak.add_argument("--heavy-shape", default=None, help="heavy shape (default: profile)")
    soak.add_argument("--heavy-every", type=float, default=None, help="heavy-shape period seconds (default: profile)")

    report = subcommands.add_parser("report", help="render markdown/CSV report from run dirs")
    report.add_argument("run_dirs", nargs="+", help="run directories to aggregate")
    report.add_argument("--out", default=None, help="report output directory")

    mock_server = subcommands.add_parser("mock-server", help="run the dev mock SSE server")
    mock_server.add_argument("--port", type=int, default=9999, help="port to bind (0 picks one)")
    mock_server.add_argument("--script", default=None, help="JSON script file: recipe list or {'recipes': [...]}")
    mock_server.add_argument("--self-test", action="store_true", help="send 3 scripted requests, then exit 0/1")

    return parser


@dataclasses.dataclass
class _RunContext:
    args: argparse.Namespace
    command: str
    engine: EngineProfile
    profile: WorkloadProfile
    model: str
    base_url: str
    run_dir: Path
    seed: int
    pool: PayloadPool
    manifest: dict
    calibration: Calibration | None = None


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "model"


def _git_sha() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


def _dependency_versions() -> dict:
    versions: dict = {}
    for name in (
        "httpx",
        "numpy",
        "pillow",
        "pyyaml",
        "psutil",
        "nvidia-ml-py",
        "opencv-python-headless",
    ):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _gpu_info() -> dict | None:
    sampler = GpuSampler()
    if not sampler.available():
        return None
    return sampler.sample() or None


def _resolve_engine(args: argparse.Namespace) -> EngineProfile:
    if args.engine:
        return load_engine(args.engine)
    base_url = (args.base_url or "").rstrip("/")
    root = base_url[: -len("/v1")] if base_url.endswith("/v1") else base_url
    return EngineProfile(
        name="custom",
        display_name="Custom endpoint",
        default_model=args.model or "default",
        base_url=base_url,
        health_url=f"{root}/health",
        metrics_url=f"{root}/metrics",
        metrics_adapter="none",
        capabilities=dict(_DEFAULT_CAPABILITIES),
        launch=None,
    )


def _load_run_calibration(
    args: argparse.Namespace, model: str
) -> tuple[str | None, Calibration | None]:
    if args.calibration:
        return args.calibration, load_calibration(Path(args.calibration))
    default_path = Path("profiles") / "calibrations" / f"{_slug(model)}.json"
    if default_path.exists():
        return str(default_path), load_calibration(default_path)
    return None, None


def _calibration_manifest(
    path: str | None, calibration: Calibration | None
) -> dict | None:
    if path is None:
        return None
    return {
        "path": path,
        "calibration": dataclasses.asdict(calibration) if calibration is not None else None,
    }


def _apply_visual_format_variant(
    profile: WorkloadProfile, args: argparse.Namespace
) -> WorkloadProfile:
    visual_format = (args.variants or {}).get("visual_format")
    if not visual_format:
        return profile
    if visual_format not in ("image_sequence", "image_url", "video_url"):
        raise ValueError(
            f"unknown visual_format variant {visual_format!r}; "
            "expected image_sequence, image_url, or video_url"
        )
    targets = (
        list(args.shapes)
        if getattr(args, "shapes", None)
        else (
            [args.shape]
            if getattr(args, "shape", None)
            else ["C-video", "C-images"]
        )
    )
    updated_shapes = dict(profile.shapes)
    for name in targets:
        if name in updated_shapes:
            updated_shapes[name] = dataclasses.replace(
                updated_shapes[name], visual_path=visual_format
            )
    return dataclasses.replace(profile, shapes=updated_shapes)


def _run_dir(args: argparse.Namespace, command: str, engine_name: str, model: str) -> Path:
    if args.out:
        return Path(args.out)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%SZ")
    return Path("results") / f"{stamp}_{_slug(engine_name)}_{_slug(model)}_{command}"


def _prepare_run(args: argparse.Namespace, command: str) -> _RunContext:
    engine = _resolve_engine(args)
    model = args.model or engine.default_model
    base_url = (args.base_url or engine.base_url or "").rstrip("/")
    if not base_url:
        raise RuntimeError("--base-url (or an engine with base_url) is required")
    profile = _apply_visual_format_variant(load_profile(args.profile), args)
    cal_path, calibration = _load_run_calibration(args, model)
    run_dir = _run_dir(args, command, engine.name, model)
    seed = int(args.seed)
    pool = PayloadPool(profile, seed, budget_mb=args.pool_budget_mb)
    quiet = None
    if not args.skip_telemetry:
        quiet = quiet_gpu_check(GpuSampler(), 2.0)
        if quiet.get("gpu_contended") and not args.allow_contended:
            print(
                "warning: GPU appears contended; pass --allow-contended to acknowledge",
                file=sys.stderr,
            )
    manifest = {
        "command": command,
        "command_line": " ".join(getattr(args, "command_line", [])),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
        "python_version": platform.python_version(),
        "dependency_versions": _dependency_versions(),
        "profile": {"path": str(args.profile), "sha256": _sha256(Path(args.profile))},
        "weights": dict(profile.weights),
        "calibration": _calibration_manifest(cal_path, calibration),
        "engine": {
            "name": engine.name,
            "display_name": engine.display_name,
            "default_model": engine.default_model,
            "base_url": engine.base_url,
            "health_url": engine.health_url,
            "metrics_url": engine.metrics_url,
            "metrics_adapter": engine.metrics_adapter,
            "capabilities": dict(engine.capabilities),
        },
        "base_url": base_url,
        "model": model,
        "seed": seed,
        "flags": dict(vars(args)),
        "host": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
        },
        "gpu": _gpu_info(),
        "quiet_gpu": quiet,
        "pool_stats": None,
        "cold_start_s": None,
    }
    write_manifest(run_dir, **manifest)
    return _RunContext(
        args=args,
        command=command,
        engine=engine,
        profile=profile,
        model=model,
        base_url=base_url,
        run_dir=run_dir,
        seed=seed,
        pool=pool,
        manifest=manifest,
        calibration=calibration,
    )


def _finish(ctx: _RunContext, summary: dict, exit_code: int = 0) -> int:
    (ctx.run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    ctx.manifest["pool_stats"] = ctx.pool.stats()
    write_manifest(ctx.run_dir, **ctx.manifest)
    return exit_code


def _shape_spec(ctx: _RunContext, name: str):
    try:
        return ctx.profile.shapes[name]
    except KeyError:
        raise ValueError(f"unknown shape {name!r} in profile {ctx.profile.path}") from None


def _inner_schema(profile: WorkloadProfile, shape_spec) -> dict | None:
    if shape_spec.schema_key is None:
        return None
    entry = profile.schemas.get(shape_spec.schema_key) or {}
    schema = entry.get("schema")
    return schema if isinstance(schema, dict) else None


def _capability_miss(
    shape_spec, capabilities: dict, variants: dict | None = None
) -> str | None:
    if shape_spec.visual_path == "video_url" and not capabilities.get("video_url", False):
        return "video_url capability missing"
    schema_off = (variants or {}).get("schema") == "off"
    if (
        shape_spec.schema_key is not None
        and not schema_off
        and not capabilities.get("json_schema", False)
    ):
        return "json_schema capability missing"
    return None


def _apply_request_flags(
    specs: list[RequestSpec], args: argparse.Namespace
) -> list[RequestSpec]:
    overrides: dict = {}
    if args.timeout is not None:
        overrides["timeout_s"] = args.timeout
    if getattr(args, "no_stream", False):
        overrides["stream"] = False
    if not overrides:
        return specs
    return [dataclasses.replace(spec, **overrides) for spec in specs]


def _reindex_spec(spec: RequestSpec, request_id: str) -> RequestSpec:
    codes = frame_codes_for_request(spec.shape, request_id, len(spec.expected_codes))
    marker = f"__codes:{','.join(codes)}__"
    text_blocks = [
        re.sub(r"__codes:[0-9,]+__", marker, block)
        if "__codes:" in block
        else block
        for block in spec.text_blocks
    ]
    return dataclasses.replace(
        spec,
        request_id=request_id,
        expected_codes=codes,
        text_blocks=text_blocks,
    )


def _reindex(specs: list[RequestSpec], start: int) -> list[RequestSpec]:
    return [
        _reindex_spec(spec, f"r-{start + offset:06d}")
        for offset, spec in enumerate(specs)
    ]


def _make_client(ctx: _RunContext, args: argparse.Namespace) -> StreamClient:
    capabilities = ctx.engine.capabilities
    schema_off = (args.variants or {}).get("schema") == "off"
    return StreamClient(
        base_url=ctx.base_url,
        stream_usage=bool(capabilities.get("stream_usage", True)),
        json_schema=bool(capabilities.get("json_schema", True)) and not schema_off,
        timeout_s=args.timeout if args.timeout is not None else 30.0,
        model=ctx.model,
        schemas=ctx.profile.schemas,
        extra_body=bool(capabilities.get("extra_body", True)),
    )


def _gpu_contended_flag(ctx: _RunContext) -> bool:
    return bool((ctx.manifest.get("quiet_gpu") or {}).get("gpu_contended"))


def _request_row(
    spec: RequestSpec,
    result: RequestResult,
    outcome: GateOutcome,
    *,
    concurrency: int | None = None,
    rate: float | None = None,
) -> dict:
    metrics = derived_metrics(result)
    sched_lag_ms = max(
        0.0, (result.t_send - result.t_sched) * 1000.0 - result.prep_ms
    )
    row = {
        "request_id": result.request_id,
        "shape": result.shape,
        "scenario": result.scenario,
        "tier": result.tier,
        "valid": outcome.valid,
        "sla_met": outcome.sla_met,
        "frame_class": outcome.frame_class,
        "gate_error_class": outcome.error_class,
        "gate_reason": outcome.reason,
        "error_class": result.error_class,
        "http_status": result.http_status,
        "finish_reason": result.finish_reason,
        "usage": result.usage,
        "usage_missing": result.usage_missing,
        "text_excerpt": result.text_excerpt,
        "itl": result.itl,
        "prep_ms": result.prep_ms,
        "scheduling_lag_ms": sched_lag_ms,
        "censored": result.censored,
        "n_images": result.n_images,
        "ttft_ms": metrics["ttft_ms"],
        "ttfc_ms": metrics["ttfc_ms"],
        "tpot_ms": metrics["tpot_ms"],
        "e2e_ms": metrics["e2e_ms"],
        "prefill_tps": metrics["prefill_tps"],
        "decode_tps": metrics["decode_tps"],
    }
    if concurrency is not None:
        row["concurrency"] = concurrency
    if rate is not None:
        row["rate"] = rate
    return row


def _evaluate(
    ctx: _RunContext,
    shape_spec,
    warmup_n: int,
    specs: list[RequestSpec],
    cell_run: CellRun,
    *,
    concurrency: int | None = None,
    rate: float | None = None,
) -> tuple[list[GateOutcome], list[dict]]:
    inner_schema = _inner_schema(ctx.profile, shape_spec)
    by_id = {result.request_id: result for result in cell_run.results}
    outcomes: list[GateOutcome] = []
    rows: list[dict] = []
    for spec in specs[warmup_n:]:
        result = by_id[spec.request_id]
        outcome = evaluate_gate(
            spec, result, shape_spec, shape_spec.request_e2e_s, inner_schema
        )
        outcomes.append(outcome)
        rows.append(
            _request_row(spec, result, outcome, concurrency=concurrency, rate=rate)
        )
    return outcomes, rows


async def _closed_cell(
    ctx: _RunContext,
    args: argparse.Namespace,
    client: StreamClient,
    shape_name: str,
    shape_spec,
    n_workers: int,
    requests: int | None = None,
    warmup: int | None = None,
    tier_mix: dict[str, float] | None = None,
) -> dict:
    requests_n = args.requests if requests is None else requests
    warmup_n = args.warmup if warmup is None else warmup
    specs = _apply_request_flags(
        gen_requests(
            ctx.profile,
            ctx.seed,
            requests_n + warmup_n,
            shape=shape_name,
            tier_mix=tier_mix,
            calibration=ctx.calibration,
        ),
        args,
    )
    await asyncio.to_thread(
        ctx.pool.prepare, shape_name, [spec.request_id for spec in specs]
    )
    cell_run = await run_closed_loop(client, specs, ctx.pool, n_workers, warmup_n, shape_name)
    outcomes, rows = _evaluate(
        ctx, shape_spec, warmup_n, specs, cell_run, concurrency=n_workers
    )
    for row in rows:
        append_jsonl(ctx.run_dir / "requests.jsonl", row)
    summary = summarize_cell(cell_run.results, outcomes, shape_spec, cell_run.wall_s)
    summary["concurrency"] = n_workers
    summary["flags"]["client_overloaded"] = bool(cell_run.flags.get("client_overloaded"))
    summary["flags"]["gpu_contended"] = _gpu_contended_flag(ctx)
    return summary


async def _open_cell(
    ctx: _RunContext,
    client: StreamClient,
    shape_name: str,
    shape_spec,
    schedule: list[float],
    specs: list[RequestSpec],
    offered_lambda: float | None,
    max_inflight: int = 64,
) -> dict:
    await asyncio.to_thread(
        ctx.pool.prepare, shape_name, [spec.request_id for spec in specs]
    )
    cell_run = await run_open_loop(
        client, specs, ctx.pool, schedule, shape_name, max_inflight
    )
    outcomes, rows = _evaluate(
        ctx, shape_spec, 0, specs, cell_run, rate=offered_lambda
    )
    for row in rows:
        append_jsonl(ctx.run_dir / "requests.jsonl", row)
    summary = summarize_cell(
        cell_run.results, outcomes, shape_spec, cell_run.wall_s, offered_lambda
    )
    summary["flags"]["client_overloaded"] = bool(cell_run.flags.get("client_overloaded"))
    summary["flags"]["gpu_contended"] = _gpu_contended_flag(ctx)
    return summary


async def _run_with_telemetry_and_launch(args, ctx: _RunContext, work):
    handle = None
    if args.launch:
        if ctx.engine.launch is None:
            print(
                f"warning: engine {ctx.engine.name!r} has no launch configuration; "
                "using the existing endpoint",
                file=sys.stderr,
            )
        else:
            launch = dict(ctx.engine.launch)
            launch["argv"] = [*launch["argv"], *(args.launch_args or [])]
            handle = ServerHandle(
                dataclasses.replace(ctx.engine, launch=launch), ctx.model
            )
            ctx.manifest["cold_start_s"] = await handle.start()
    stop = asyncio.Event()
    telemetry_task = None
    if not args.skip_telemetry:
        samplers: dict = {"gpu": GpuSampler(), "host": HostSampler()}
        if ctx.engine.metrics_adapter != "none" and ctx.engine.metrics_url:
            samplers["engine"] = EngineMetricsSampler(
                ctx.engine.metrics_url, ctx.engine.metrics_adapter
            )
        telemetry_task = asyncio.create_task(
            sample_loop(
                samplers,
                ctx.run_dir / "telemetry.jsonl",
                stop=stop,
            )
        )
    try:
        return await work()
    finally:
        stop.set()
        if telemetry_task is not None:
            await telemetry_task
        if handle is not None:
            await handle.stop()


def _concurrencies(args: argparse.Namespace, shape_spec) -> list[int]:
    if args.concurrency:
        return list(args.concurrency)
    return list(shape_spec.concurrency_gpu)


def _run_grid(
    ctx: _RunContext,
    args: argparse.Namespace,
    command: str,
    concurrencies_override: list[int] | None = None,
) -> int:
    cells: list[dict] = []
    shapes = args.shapes or list(ctx.profile.shapes)

    async def work() -> None:
        client = _make_client(ctx, args)
        try:
            for shape_name in shapes:
                shape_spec = _shape_spec(ctx, shape_name)
                workers = concurrencies_override or _concurrencies(args, shape_spec)
                for n_workers in workers:
                    miss = _capability_miss(
                        shape_spec, ctx.engine.capabilities, args.variants
                    )
                    if miss is not None:
                        cells.append(
                            {
                                "shape": shape_name,
                                "concurrency": n_workers,
                                "unsupported": miss,
                                "n_total": 0,
                                "n_valid": 0,
                            }
                        )
                        continue
                    cells.append(
                        await _closed_cell(
                            ctx, args, client, shape_name, shape_spec, n_workers
                        )
                    )
        finally:
            await client.close()

    asyncio.run(_run_with_telemetry_and_launch(args, ctx, work))
    return _finish(ctx, {"command": command, "shapes": shapes, "cells": cells})


def _cmd_sweep(args: argparse.Namespace) -> int:
    ctx = _prepare_run(args, "sweep")
    return _run_grid(ctx, args, "sweep")


def _cmd_latency(args: argparse.Namespace) -> int:
    ctx = _prepare_run(args, "latency")
    return _run_grid(ctx, args, "latency", concurrencies_override=[1])


def _smoke_shapes(args: argparse.Namespace, profile: WorkloadProfile) -> list[str]:
    if args.shapes:
        return list(args.shapes)
    shapes: list[str] = []
    for name, shape_spec in profile.shapes.items():
        if shape_spec.schema_key is None:
            continue
        entry = profile.schemas.get(shape_spec.schema_key) or {}
        schema = entry.get("schema") or {}
        properties = schema.get("properties") or {}
        required = schema.get("required") or []
        if "frame_codes" in properties or "frame_codes" in required:
            shapes.append(name)
    return shapes or list(profile.shapes)


def _cutoff_limit(shape: str) -> float | None:
    if shape == "A":
        return _SMOKE_CUTOFF_A_S
    if shape.startswith("C"):
        return _SMOKE_CUTOFF_C_S
    return None


def _cutoff_hit(results: list[RequestResult]) -> str | None:
    for result in results:
        limit = _cutoff_limit(result.shape)
        if limit is None:
            continue
        if result.censored or (result.t_end - result.t_send) > limit:
            return f"{result.shape} exceeded the {limit:g}s smoke cutoff"
    return None


def _probe_spec(
    request_id: str,
    text: str,
    timeout_s: float,
    seed: int = 0,
    stream: bool = True,
) -> RequestSpec:
    return RequestSpec(
        request_id=request_id,
        shape="probe",
        scenario="probe",
        tier="short",
        seed=seed,
        expected_codes=["107"],
        payload_refs=["probe-frame-0"],
        text_blocks=[text],
        image_slots=[],
        max_tokens=64,
        temperature=0.0,
        top_p=1.0,
        top_k=None,
        repetition_penalty=1.0,
        reasoning_effort=None,
        schema_key=None,
        stream=stream,
        timeout_s=timeout_s,
    )


async def _question_mark_probe(
    ctx: _RunContext, args: argparse.Namespace, client: StreamClient
) -> dict:
    probes = []
    for index, (width, height) in enumerate(_QUESTION_MARK_SIZES):
        frame = make_frame(ctx.seed + index, width, height, "107")
        payload = PreparedPayload(
            image_uris=[
                "data:image/jpeg;base64," + base64.b64encode(frame).decode("ascii")
            ],
            video_uri=None,
            n_images=1,
        )
        spec = _probe_spec(
            f"r-qm-{index:06d}",
            f"What three-digit code is visible in the frame? __shape:A__ __codes:107__",
            args.timeout if args.timeout is not None else 30.0,
            seed=ctx.seed + index,
            stream=not getattr(args, "no_stream", False),
        )
        result = await client.send(spec, payload, time.monotonic())
        probes.append(
            {
                "resolution": f"{width}x{height}",
                "question_runs": len(_QUESTION_RUNS_RE.findall(result.text_excerpt)),
                "error_class": result.error_class,
            }
        )
    last = probes[-1]
    return {
        "probes": probes,
        "recovered": last["error_class"] is None and last["question_runs"] == 0,
    }


def _cmd_smoke(args: argparse.Namespace) -> int:
    ctx = _prepare_run(args, "smoke")
    shapes = _smoke_shapes(args, ctx.profile)
    state: dict = {}

    async def work() -> None:
        client = _make_client(ctx, args)
        try:
            outcomes: list[GateOutcome] = []
            results: list[RequestResult] = []
            probes = []
            prompt_tokens_by_shape: dict[str, dict] = {}
            for shape_name in shapes:
                shape_spec = _shape_spec(ctx, shape_name)
                miss = _capability_miss(
                    shape_spec, ctx.engine.capabilities, args.variants
                )
                if miss is not None:
                    probes.append(
                        {
                            "shape": shape_name,
                            "unsupported": miss,
                            "n_total": 0,
                            "n_valid": 0,
                        }
                    )
                    continue
                specs = _apply_request_flags(
                    gen_requests(
                        ctx.profile,
                        ctx.seed,
                        args.gate_calls,
                        shape=shape_name,
                        calibration=ctx.calibration,
                    ),
                    args,
                )
                await asyncio.to_thread(
                    ctx.pool.prepare, shape_name, [spec.request_id for spec in specs]
                )
                cell_run = await run_closed_loop(client, specs, ctx.pool, 1, 0, shape_name)
                cell_outcomes, rows = _evaluate(ctx, shape_spec, 0, specs, cell_run)
                for row in rows:
                    append_jsonl(ctx.run_dir / "requests.jsonl", row)
                outcomes.extend(cell_outcomes)
                results.extend(cell_run.results)
                token_counts = [
                    int((result.usage or {}).get("prompt_tokens"))
                    for result in cell_run.results
                    if isinstance(result.usage, dict)
                    and result.usage.get("prompt_tokens") is not None
                ]
                if token_counts:
                    prompt_tokens_by_shape[shape_name] = {
                        "min": min(token_counts),
                        "median": statistics.median(token_counts),
                        "max": max(token_counts),
                    }
                probes.append(
                    {
                        "shape": shape_name,
                        "n_total": len(cell_run.results),
                        "n_valid": sum(1 for outcome in cell_outcomes if outcome.valid),
                    }
                )
            question_mark = await _question_mark_probe(ctx, args, client)
        finally:
            await client.close()
        state["outcomes"] = outcomes
        state["results"] = results
        state["probes"] = probes
        state["prompt_tokens_by_shape"] = prompt_tokens_by_shape
        state["question_mark"] = question_mark

    asyncio.run(_run_with_telemetry_and_launch(args, ctx, work))

    outcomes: list[GateOutcome] = state["outcomes"]
    frame_counts = {"pass": 0, "fail": 0, "inconclusive": 0, "n/a": 0}
    for outcome in outcomes:
        frame_counts[outcome.frame_class] += 1
    n_total = len(outcomes)
    n_valid = sum(1 for outcome in outcomes if outcome.valid)
    valid_rate = n_valid / n_total if n_total else 0.0
    threshold = float(ctx.profile.thresholds.get("json_valid_rate", 0.999))
    cutoff_reason = _cutoff_hit(state["results"])
    frame_gate_inconclusive = (
        frame_counts["fail"] == 0
        and frame_counts["pass"] == 0
        and frame_counts["inconclusive"] > 0
    )
    gates_pass = (
        frame_counts["fail"] == 0 and valid_rate >= threshold and cutoff_reason is None
    )
    summary = {
        "command": "smoke",
        "shapes": shapes,
        "gates": {
            "pass": gates_pass,
            "frame": frame_counts,
            "frame_gate_inconclusive": frame_gate_inconclusive,
            "prompt_tokens_by_shape": state["prompt_tokens_by_shape"],
            "json_valid": n_valid,
            "json_total": n_total,
            "json_valid_rate": valid_rate,
            "json_threshold": threshold,
            "disqualified": {"hit": cutoff_reason is not None, "reason": cutoff_reason},
            "question_mark": state["question_mark"],
        },
        "probes": state["probes"],
    }
    return _finish(ctx, summary, exit_code=0 if gates_pass else 2)


def _auto_stop_thresholds(profile: WorkloadProfile) -> dict:
    hard = profile.thresholds.get("hard_stop") or {}
    return {
        "p99_s": hard.get("p99_s"),
        "min_goodput_ratio": hard.get("goodput_ratio", hard.get("min_goodput_ratio")),
        "max_error_rate": hard.get("error_rate", hard.get("max_error_rate")),
    }


def _ramp_tier_mix(profile: WorkloadProfile, shape_name: str) -> dict[str, float] | None:
    if shape_name != "A":
        return None
    raw = (profile.schedules.get("ramp") or {}).get("tier_mix")
    if not isinstance(raw, dict):
        return None
    filtered = {
        str(key): float(value)
        for key, value in raw.items()
        if str(key) in profile.tiers and float(value) > 0
    }
    return filtered or None


def _knee_passed(
    cell: dict,
    hard_reason: str | None,
    shape_spec,
    profile: WorkloadProfile,
    baseline_summary: dict | None,
) -> bool:
    if hard_reason is not None:
        return False
    e2e = (cell.get("percentiles") or {}).get("e2e_ms") or {}
    if not shape_spec.provisional and isinstance(shape_spec.sla, dict):
        p95_bound_s = shape_spec.sla.get("p95")
        cur_p95_ms = e2e.get("p95")
        if (
            p95_bound_s is not None
            and cur_p95_ms is not None
            and cur_p95_ms / 1000.0 > float(p95_bound_s)
        ):
            return False
    if baseline_summary is not None:
        base_p50 = (
            (baseline_summary.get("percentiles") or {})
            .get("e2e_ms", {})
            .get("p50")
        )
        cur_p50 = e2e.get("p50")
        drift_limit = float(
            (profile.thresholds.get("degradation") or {}).get("p50_drift", 0.25)
        )
        if base_p50 and base_p50 > 0 and cur_p50 is not None:
            if (cur_p50 - base_p50) / base_p50 > drift_limit:
                return False
    return True


def _default_ramp_rates(profile: WorkloadProfile) -> list[float]:
    ramp_cfg = profile.schedules.get("ramp") or {}
    rates = ramp_cfg.get("gpu")
    if not rates:
        return [0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0]
    return [float(rate) for rate in rates]


def _load_baseline_summary(run_dir: Path) -> dict | None:
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    baseline = summary.get("baseline")
    if isinstance(baseline, dict):
        return baseline
    for cell in summary.get("cells") or []:
        if isinstance(cell, dict) and not cell.get("unsupported") and cell.get("n_valid", 0) > 0:
            return cell
    return None


async def _ramp_baseline(
    ctx: _RunContext,
    args: argparse.Namespace,
    client: StreamClient,
    shape_name: str,
    shape_spec,
    next_id: int,
    tier_mix: dict[str, float] | None = None,
) -> tuple[dict | None, int]:
    if args.baseline_run:
        return _load_baseline_summary(Path(args.baseline_run)), next_id
    if args.baseline_seconds is not None:
        started = time.monotonic()
        deadline = started + args.baseline_seconds
        results: list[RequestResult] = []
        outcomes: list[GateOutcome] = []
        while True:
            specs = _reindex(
                _apply_request_flags(
                    gen_requests(
                        ctx.profile,
                        ctx.seed + len(results),
                        1,
                        shape=shape_name,
                        tier_mix=tier_mix,
                        calibration=ctx.calibration,
                    ),
                    args,
                ),
                next_id,
            )
            next_id += 1
            await asyncio.to_thread(
                ctx.pool.prepare, shape_name, [spec.request_id for spec in specs]
            )
            cell_run = await run_closed_loop(client, specs, ctx.pool, 1, 0, shape_name)
            cell_outcomes, rows = _evaluate(
                ctx, shape_spec, 0, specs, cell_run, concurrency=1
            )
            for row in rows:
                append_jsonl(ctx.run_dir / "requests.jsonl", row)
            results.extend(cell_run.results)
            outcomes.extend(cell_outcomes)
            if time.monotonic() >= deadline:
                break
        summary = summarize_cell(
            results, outcomes, shape_spec, time.monotonic() - started
        )
        summary["flags"]["gpu_contended"] = _gpu_contended_flag(ctx)
        return summary, next_id
    baseline = await _closed_cell(
        ctx,
        args,
        client,
        shape_name,
        shape_spec,
        1,
        requests=10,
        warmup=1,
        tier_mix=tier_mix,
    )
    return baseline, next_id + 11


def _cmd_ramp(args: argparse.Namespace) -> int:
    ctx = _prepare_run(args, "ramp")
    shape_name = args.shape or "A"
    shape_spec = _shape_spec(ctx, shape_name)
    rates = args.rates or _default_ramp_rates(ctx.profile)
    thresholds = _auto_stop_thresholds(ctx.profile)
    tier_mix = _ramp_tier_mix(ctx.profile, shape_name)
    state: dict = {"cells": [], "baseline": None, "auto_stop_reason": None, "knee": None}

    async def work() -> None:
        client = _make_client(ctx, args)
        try:
            state["baseline"], next_id = await _ramp_baseline(
                ctx, args, client, shape_name, shape_spec, 1, tier_mix=tier_mix
            )
            steps: list[dict] = []
            for step_index, rate in enumerate(rates):
                schedule = poisson_schedule(rate, args.step_seconds, ctx.seed + step_index)
                if not schedule:
                    empty = {
                        "shape": shape_name,
                        "rate": rate,
                        "n_total": 0,
                        "n_valid": 0,
                        "passed": True,
                        "error_rate": 0.0,
                        "goodput": 0.0,
                        "goodput_ratio": 0.0,
                    }
                    steps.append(empty)
                    state["cells"].append(empty)
                    continue
                specs = _reindex(
                    _apply_request_flags(
                        gen_requests(
                            ctx.profile,
                            ctx.seed + step_index,
                            len(schedule),
                            shape=shape_name,
                            tier_mix=tier_mix,
                            calibration=ctx.calibration,
                        ),
                        args,
                    ),
                    next_id,
                )
                next_id += len(specs)
                cell = await _open_cell(
                    ctx, client, shape_name, shape_spec, schedule, specs, rate
                )
                cell["rate"] = rate
                hard_reason = auto_stop_check(cell, thresholds)
                cell["passed"] = _knee_passed(
                    cell, hard_reason, shape_spec, ctx.profile, state["baseline"]
                )
                if hard_reason is not None:
                    cell["auto_stop_reason"] = hard_reason
                    state["auto_stop_reason"] = hard_reason
                steps.append(cell)
                state["cells"].append(cell)
                if hard_reason is not None:
                    break
            state["knee"] = knee_bracket(steps)
        finally:
            await client.close()

    asyncio.run(_run_with_telemetry_and_launch(args, ctx, work))
    summary = {
        "command": "ramp",
        "shape": shape_name,
        "rates": list(rates),
        "step_seconds": args.step_seconds,
        "baseline": state["baseline"],
        "cells": state["cells"],
        "auto_stop_reason": state["auto_stop_reason"],
        "knee_bracket": list(state["knee"]) if state["knee"] else None,
    }
    return _finish(ctx, summary, exit_code=2 if state["auto_stop_reason"] else 0)


def _cmd_storm(args: argparse.Namespace) -> int:
    ctx = _prepare_run(args, "storm")
    shape_name = args.shape or "A"
    shape_spec = _shape_spec(ctx, shape_name)
    storm_cfg = ctx.profile.schedules.get("storm") or {}
    burst_count = (
        args.burst_count
        if args.burst_count is not None
        else int(storm_cfg.get("burst_count", 40))
    )
    burst_window = (
        args.burst_window
        if args.burst_window is not None
        else float(storm_cfg.get("burst_window_s", 4.0))
    )
    baseline_rps = args.baseline_rps if args.baseline_rps is not None else 1.0
    schedule = storm_schedule(baseline_rps, burst_count, burst_window, ctx.seed)
    state: dict = {}

    async def work() -> None:
        client = _make_client(ctx, args)
        try:
            specs = _reindex(
                _apply_request_flags(
                    gen_requests(
                        ctx.profile,
                        ctx.seed,
                        len(schedule),
                        shape=shape_name,
                        calibration=ctx.calibration,
                    ),
                    args,
                ),
                1,
            )
            cell = await _open_cell(
                ctx, client, shape_name, shape_spec, schedule, specs, baseline_rps
            )
            cell["kind"] = "storm"
            cell["rate"] = baseline_rps
            state["cell"] = cell
        finally:
            await client.close()

    asyncio.run(_run_with_telemetry_and_launch(args, ctx, work))
    summary = {
        "command": "storm",
        "shape": shape_name,
        "storm": {
            "baseline_rps": baseline_rps,
            "burst_count": burst_count,
            "burst_window_s": burst_window,
            "requests": len(schedule),
        },
        "cells": [state["cell"]],
    }
    return _finish(ctx, summary)


def _mixed_specs(
    ctx: _RunContext,
    args: argparse.Namespace,
    entries: list[tuple[float, str]],
    start_id: int = 1,
) -> list[RequestSpec]:
    indices_by_shape: dict[str, list[int]] = {}
    for index, (_, shape) in enumerate(entries):
        indices_by_shape.setdefault(shape, []).append(index)
    specs: list[RequestSpec] = []
    for order, (shape, indices) in enumerate(sorted(indices_by_shape.items())):
        generated = gen_requests(
            ctx.profile,
            ctx.seed + order,
            len(indices),
            shape=shape,
            calibration=ctx.calibration,
        )
        for index, spec in zip(indices, generated):
            specs.append(_reindex_spec(spec, f"r-{start_id + index:06d}"))
    return _apply_request_flags(specs, args)


async def _mixed_cells(
    ctx: _RunContext,
    args: argparse.Namespace,
    client: StreamClient,
    entries: list[tuple[float, str]],
    rate_a: float,
    max_inflight: int = 64,
    *,
    heavy_every_s: float | None = None,
    start_id: int = 1,
) -> tuple[list[dict], list[RequestResult]]:
    specs = _mixed_specs(ctx, args, entries, start_id=start_id)
    shapes = sorted({spec.shape for spec in specs})
    for shape_name in shapes:
        await asyncio.to_thread(
            ctx.pool.prepare,
            shape_name,
            [spec.request_id for spec in specs if spec.shape == shape_name],
        )
    if len(shapes) == 1:
        shape_name = shapes[0]
        run_shapes = [shape_name]
        runs = [
            await run_open_loop(
                client,
                specs,
                ctx.pool,
                [t for t, _ in entries],
                shape_name,
                max_inflight,
            )
        ]
    else:
        run_shapes = shapes
        runs = await asyncio.gather(
            *(
                run_open_loop(
                    client,
                    [spec for spec in specs if spec.shape == shape_name],
                    ctx.pool,
                    [t for t, entry_shape in entries if entry_shape == shape_name],
                    shape_name,
                    max_inflight,
                )
                for shape_name in shapes
            )
        )
    cells: list[dict] = []
    merged: list[RequestResult] = []
    for shape_name, cell_run in zip(run_shapes, runs):
        shape_spec = _shape_spec(ctx, shape_name)
        shape_specs = [spec for spec in specs if spec.shape == shape_name]
        offered = (
            rate_a
            if shape_name == "A"
            else (1.0 / heavy_every_s if heavy_every_s and heavy_every_s > 0 else None)
        )
        outcomes, rows = _evaluate(
            ctx, shape_spec, 0, shape_specs, cell_run, rate=offered
        )
        for row in rows:
            append_jsonl(ctx.run_dir / "requests.jsonl", row)
        cell = summarize_cell(
            cell_run.results, outcomes, shape_spec, cell_run.wall_s, offered
        )
        cell["kind"] = "mixed"
        cell["flags"]["client_overloaded"] = bool(cell_run.flags.get("client_overloaded"))
        cell["flags"]["gpu_contended"] = _gpu_contended_flag(ctx)
        cells.append(cell)
        merged.extend(cell_run.results)
    return cells, merged


def _cmd_mixed(args: argparse.Namespace) -> int:
    ctx = _prepare_run(args, "mixed")
    mixed_cfg = ctx.profile.schedules.get("mixed") or {}
    heavy_shape = args.heavy_shape or mixed_cfg.get("heavy_shape", "C-images")
    heavy_every = (
        args.heavy_every
        if args.heavy_every is not None
        else float(mixed_cfg.get("heavy_every_s", 10.0))
    )
    rate_a = args.rates[0] if args.rates else 1.0
    duration = args.duration if args.duration is not None else 60.0
    a_spec = _shape_spec(ctx, "A")
    _shape_spec(ctx, heavy_shape)
    entries = mixed_schedule(rate_a, heavy_shape, heavy_every, duration, ctx.seed)
    state: dict = {"baseline": None, "cells": [], "hol_interference_ratio": None}

    async def work() -> None:
        client = _make_client(ctx, args)
        try:
            baseline, next_id = await _ramp_baseline(
                ctx, args, client, "A", a_spec, 1
            )
            state["baseline"] = baseline
            cells, _ = await _mixed_cells(
                ctx,
                args,
                client,
                entries,
                rate_a,
                heavy_every_s=heavy_every,
                start_id=next_id,
            )
            state["cells"] = cells
            mixed_a = next((c for c in cells if c.get("shape") == "A"), None)
            base_p95 = (
                ((baseline or {}).get("percentiles") or {})
                .get("e2e_ms", {})
                .get("p95")
            )
            mixed_p95 = (
                ((mixed_a or {}).get("percentiles") or {})
                .get("e2e_ms", {})
                .get("p95")
            )
            if base_p95 and base_p95 > 0 and mixed_p95 is not None:
                state["hol_interference_ratio"] = mixed_p95 / base_p95
        finally:
            await client.close()

    asyncio.run(_run_with_telemetry_and_launch(args, ctx, work))
    summary = {
        "command": "mixed",
        "mixed": {
            "rate_a": rate_a,
            "heavy_shape": heavy_shape,
            "heavy_every_s": heavy_every,
            "duration_s": duration,
            "baseline": state["baseline"],
            "hol_interference_ratio": state["hol_interference_ratio"],
        },
        "cells": state["cells"],
    }
    return _finish(ctx, summary)


def _soak_mix(args: argparse.Namespace, profile: WorkloadProfile) -> tuple[str, float]:
    cfg = profile.schedules.get("mixed") or {}
    heavy_shape = args.heavy_shape or cfg.get("heavy_shape", "C-images")
    heavy_every = (
        args.heavy_every
        if args.heavy_every is not None
        else float(cfg.get("heavy_every_s", 10.0))
    )
    if args.mix:
        shape_part, separator, every_part = args.mix.partition(":")
        if not separator or not shape_part:
            raise ValueError("--mix expects shape:heavy_every_s, e.g. C-images:10")
        heavy_shape = shape_part
        heavy_every = float(every_part)
    return heavy_shape, heavy_every


def _decile_describe(rows: list[RequestResult]) -> dict:
    errors = sum(1 for result in rows if result.error_class is not None)
    e2e = [(result.t_end - result.t_send) * 1000.0 for result in rows]
    return {
        "n": len(rows),
        "e2e_p50_ms": percentile(e2e, 0.5),
        "errors": errors,
        "error_rate": errors / len(rows) if rows else 0.0,
        "throughput_rps": 0.0,
    }


def _decile_stats(results: list[RequestResult]) -> dict:
    if not results:
        return {"span_s": 0.0, "first": _decile_describe([]), "last": _decile_describe([])}
    t0 = min(result.t_send for result in results)
    span = max(result.t_end for result in results) - t0
    buckets: dict[int, list[RequestResult]] = {}
    for result in results:
        index = min(9, int((result.t_send - t0) / span * 10)) if span > 0 else 0
        buckets.setdefault(index, []).append(result)
    first = _decile_describe(buckets.get(0, []))
    last = _decile_describe(buckets.get(9, []))
    if span > 0:
        first["throughput_rps"] = first["n"] / (span / 10.0)
        last["throughput_rps"] = last["n"] / (span / 10.0)
    return {
        "span_s": span,
        "first": first,
        "last": last,
        "drift": {
            "e2e_p50_delta_ms": last["e2e_p50_ms"] - first["e2e_p50_ms"],
            "throughput_delta_rps": last["throughput_rps"] - first["throughput_rps"],
        },
    }


def _cmd_soak(args: argparse.Namespace) -> int:
    ctx = _prepare_run(args, "soak")
    heavy_shape, heavy_every = _soak_mix(args, ctx.profile)
    rate_a = args.rates[0] if args.rates else 1.0
    duration_s = args.hours * 3600.0
    max_inflight = args.concurrency[0] if args.concurrency else 64
    _shape_spec(ctx, "A")
    _shape_spec(ctx, heavy_shape)
    entries = mixed_schedule(rate_a, heavy_shape, heavy_every, duration_s, ctx.seed)
    state: dict = {}

    async def work() -> None:
        client = _make_client(ctx, args)
        try:
            cells, merged = await _mixed_cells(
                ctx,
                args,
                client,
                entries,
                rate_a,
                max_inflight,
                heavy_every_s=heavy_every,
            )
        finally:
            await client.close()
        errors = sum(cell["n_total"] - cell["n_valid"] for cell in cells)
        state["cells"] = cells
        state["soak"] = {
            "duration_s": duration_s,
            "rate_a": rate_a,
            "heavy_shape": heavy_shape,
            "heavy_every_s": heavy_every,
            "max_inflight": max_inflight,
            "max_errors": args.max_errors,
            "errors": errors,
            "max_errors_exceeded": errors > args.max_errors,
            "deciles": _decile_stats(merged),
        }

    asyncio.run(_run_with_telemetry_and_launch(args, ctx, work))
    summary = {"command": "soak", "soak": state["soak"], "cells": state["cells"]}
    return _finish(
        ctx, summary, exit_code=2 if state["soak"]["max_errors_exceeded"] else 0
    )


def _cmd_calibrate(args: argparse.Namespace) -> int:
    ctx = _prepare_run(args, "calibrate")
    measured: dict[str, int] = {}
    samples: list[float] = []
    tier_bases: dict[str, tuple[str, int]] = {}
    n_filler = 20

    async def work() -> None:
        client = _make_client(ctx, args)
        try:
            for order, tier_name in enumerate(sorted(ctx.profile.tiers)):
                instructions = "\n".join(
                    INSTRUCTION_BANK.get(tier_name, INSTRUCTION_BANK["default"])
                )
                filler = " ".join(
                    FILLER_SENTENCES[i % len(FILLER_SENTENCES)] for i in range(n_filler)
                )
                tokens_base = await _probe_prompt_tokens(
                    client, f"calib-base-{order}", instructions, args
                )
                tokens_full = await _probe_prompt_tokens(
                    client, f"calib-full-{order}", f"{instructions}\n\n{filler}", args
                )
                tier_bases[tier_name] = (instructions, tokens_base)
                measured[tier_name] = tokens_full
                samples.append((tokens_full - tokens_base) / n_filler)

            positive = [value for value in samples if value > 0]
            if positive:
                tokens_per_sentence = sum(positive) / len(positive)
                for order, tier_name in enumerate(sorted(ctx.profile.tiers)):
                    tier = ctx.profile.tiers[tier_name]
                    instructions, tokens_base = tier_bases[tier_name]
                    target_filler = max(
                        0, round((tier.target_tokens - tokens_base) / tokens_per_sentence)
                    )
                    verify_text = (
                        f"{instructions}\n\n"
                        + " ".join(
                            FILLER_SENTENCES[i % len(FILLER_SENTENCES)]
                            for i in range(target_filler)
                        )
                        if target_filler > 0
                        else instructions
                    )
                    measured[tier_name] = await _probe_prompt_tokens(
                        client, f"calib-verify-{order}", verify_text, args
                    )
        finally:
            await client.close()

    asyncio.run(work())
    positive = [value for value in samples if value > 0]
    if positive:
        tokens_per_sentence = sum(positive) / len(positive)
    else:
        tokens_per_sentence = (
            sum(len(sentence) for sentence in FILLER_SENTENCES)
            / len(FILLER_SENTENCES)
            / 4.0
        )
    calibration = Calibration(
        model_slug=_slug(ctx.model),
        tokens_per_filler_sentence=tokens_per_sentence,
        measured=measured,
        created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    out_path = (
        Path(args.calibration)
        if args.calibration
        else Path("profiles") / "calibrations" / f"{_slug(ctx.model)}.json"
    )
    save_calibration(out_path, calibration)
    print(f"calibration saved to {out_path}", file=sys.stderr)
    return 0


async def _probe_prompt_tokens(
    client: StreamClient, request_id: str, text: str, args: argparse.Namespace
) -> int:
    spec = RequestSpec(
        request_id=request_id,
        shape="calibration",
        scenario="calibration",
        tier="short",
        seed=0,
        expected_codes=[],
        payload_refs=[],
        text_blocks=[text],
        image_slots=[],
        max_tokens=1,
        temperature=0.0,
        top_p=1.0,
        top_k=None,
        repetition_penalty=1.0,
        reasoning_effort=None,
        schema_key=None,
        stream=not getattr(args, "no_stream", False),
        timeout_s=args.timeout if args.timeout is not None else 30.0,
    )
    payload = PreparedPayload(image_uris=[], video_uri=None, n_images=0)
    result = await client.send(spec, payload, time.monotonic())
    tokens = (result.usage or {}).get("prompt_tokens")
    if result.error_class is not None or tokens is None:
        raise RuntimeError(
            f"calibration probe {request_id} failed: error_class={result.error_class}"
        )
    return int(tokens)


def _cmd_pack(args: argparse.Namespace) -> int:
    profile = load_profile(args.profile)
    if not profile.scenarios:
        raise ValueError("profile has no scenarios to render prompts from")
    dump = Path(args.dump)
    (dump / "frames").mkdir(parents=True, exist_ok=True)
    (dump / "prompts").mkdir(parents=True, exist_ok=True)
    sample_resolutions = (
        (768, 432, "107"),
        (384, 384, "233"),
        (1280, 720, "391"),
        (1600, 900, "428"),
    )
    for width, height, code in sample_resolutions:
        frame = make_frame(args.seed, width, height, code)
        (dump / "frames" / f"{width}x{height}_{code}.jpg").write_bytes(frame)
    video_frames = [
        make_frame(args.seed + index, 1280, 720, f"{100 + index}") for index in range(10)
    ]
    (dump / "sample.mp4").write_bytes(make_video(video_frames))
    scenario = next(iter(profile.scenarios.values()))
    for tier_name in ("short", "medium", "long", "alert"):
        prompt = render_system_prompt(tier_name, scenario, None)
        (dump / "prompts" / f"{tier_name}.txt").write_text(prompt, encoding="utf-8")
    print(f"pack preview written to {dump}", file=sys.stderr)
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    run_dirs = [Path(raw) for raw in args.run_dirs]
    out_path = Path(args.out) if args.out else None
    render_report(run_dirs, out_path=out_path)
    return 0


def _self_test_spec(index: int) -> RequestSpec:
    return RequestSpec(
        request_id=f"r-selftest-{index:06d}",
        shape="A",
        scenario="self-test",
        tier="short",
        seed=index,
        expected_codes=["107", "233", "391"],
        payload_refs=[],
        text_blocks=["Self-test probe __shape:A__ __codes:107,233,391__"],
        image_slots=[],
        max_tokens=32,
        temperature=0.0,
        top_p=1.0,
        top_k=None,
        repetition_penalty=1.0,
        reasoning_effort=None,
        schema_key=None,
        stream=True,
        timeout_s=10.0,
    )


async def _mock_self_test(port: int) -> int:
    client = StreamClient(
        f"http://127.0.0.1:{port}/v1",
        stream_usage=True,
        json_schema=False,
        timeout_s=10.0,
        model="mock",
    )
    try:
        ok = True
        for index in range(3):
            payload = PreparedPayload(image_uris=[], video_uri=None, n_images=0)
            result = await client.send(
                _self_test_spec(index), payload, time.monotonic()
            )
            if result.error_class is not None or result.finish_reason != "stop":
                ok = False
                print(
                    f"self-test request {index} failed: "
                    f"error_class={result.error_class} finish_reason={result.finish_reason}",
                    file=sys.stderr,
                )
        return 0 if ok else 1
    finally:
        await client.close()


def _load_mock_script(path: str | None):
    from bench.mock_server import MockScript

    if path is None:
        return MockScript(recipes=[dict(recipe) for recipe in _DEFAULT_SCRIPT_RECIPES])
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        recipes = data.get("recipes")
        if not isinstance(recipes, list):
            raise ValueError(f"{path}: expected a list of recipes under 'recipes'")
    elif isinstance(data, list):
        recipes = data
    else:
        raise ValueError(f"{path}: expected a JSON list of recipes or {{'recipes': [...]}}")
    return MockScript(recipes=list(recipes))


def _cmd_mock_server(args: argparse.Namespace) -> int:
    from bench.mock_server import create_server

    script = _load_mock_script(args.script)
    server = create_server(port=args.port, script=script, metrics_adapter=None)
    port = server.server_address[1]
    if args.self_test:
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        thread.start()
        try:
            return asyncio.run(_mock_self_test(port))
        finally:
            server.shutdown()
            server.server_close()
    try:
        print(f"mock server listening on http://127.0.0.1:{port}/v1", file=sys.stderr)
        server.serve_forever(poll_interval=0.05)
        return 0
    except KeyboardInterrupt:
        return 0
    finally:
        server.server_close()


_HANDLERS = {
    "calibrate": _cmd_calibrate,
    "pack": _cmd_pack,
    "smoke": _cmd_smoke,
    "latency": _cmd_latency,
    "sweep": _cmd_sweep,
    "ramp": _cmd_ramp,
    "storm": _cmd_storm,
    "mixed": _cmd_mixed,
    "soak": _cmd_soak,
    "report": _cmd_report,
    "mock-server": _cmd_mock_server,
}


def main(argv: list[str] | None = None, runner=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if runner is not None:
        try:
            outcome = runner(args)
        except Exception as exc:
            if getattr(args, "debug", False):
                raise
            print(f"error: {exc}", file=sys.stderr)
            return 1
        return int(outcome) if outcome is not None else 0
    args.command_line = list(argv) if argv is not None else list(sys.argv[1:])
    handler = _HANDLERS[args.command]
    try:
        return handler(args)
    except Exception as exc:
        if getattr(args, "debug", False):
            raise
        print(f"error: {exc}", file=sys.stderr)
        return 1