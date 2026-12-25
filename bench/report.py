"""Markdown report, CSV curves and tier scorecard."""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

_SUMMARY_COLUMNS = [
    "run_dir",
    "engine",
    "model",
    "command",
    "shape",
    "concurrency",
    "rate",
    "n_total",
    "n_valid",
    "error_rate",
    "goodput",
    "goodput_ratio",
    "e2e_p50_ms",
    "e2e_p95_ms",
    "e2e_p99_ms",
    "ttft_p50_ms",
    "unsupported",
]
_CURVE_COLUMNS = [
    "run_dir",
    "engine",
    "model",
    "kind",
    "shape",
    "x",
    "n_total",
    "n_valid",
    "goodput",
    "goodput_ratio",
    "error_rate",
    "e2e_p95_ms",
]
_COVERAGE_RANK_THRESHOLD = 0.8


def _read_json(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _load_runs(run_dirs: list[Path]) -> list[dict]:
    runs = []
    for run_dir in run_dirs:
        manifest = _read_json(run_dir / "manifest.json") or {}
        summary = _read_json(run_dir / "summary.json") or {}
        telemetry = _read_jsonl(run_dir / "telemetry.jsonl")
        engine = (manifest.get("engine") or {}).get("name") or "unknown"
        runs.append(
            {
                "dir": run_dir,
                "engine": str(engine),
                "model": str(manifest.get("model") or "unknown"),
                "manifest": manifest,
                "summary": summary,
                "requests": _read_jsonl(run_dir / "requests.jsonl"),
                "telemetry": telemetry,
            }
        )
    return runs


def _table(headers: list[str], rows: list[list]) -> list[str]:
    lines = [
        "| " + " | ".join(str(header) for header in headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return lines


def _fmt(value, suffix: str = "") -> str:
    if isinstance(value, (int, float)):
        return f"{value:.2f}{suffix}"
    return str(value)


def _pct(value) -> str:
    return _fmt(float(value or 0.0) * 100.0, "%")


def _cell_pct(cell: dict) -> dict:
    return (cell.get("percentiles") or {}).get("e2e_ms") or {}


def _gates_section(runs: list[dict]) -> list[str]:
    headers = [
        "engine",
        "model",
        "verdict",
        "frame pass",
        "frame fail",
        "frame inconclusive",
        "JSON valid rate",
        "disqualified",
    ]
    rows = []
    for run in runs:
        gates = run["summary"].get("gates")
        if not isinstance(gates, dict):
            continue
        frame = gates.get("frame") or {}
        disqualified = gates.get("disqualified") or {}
        rows.append(
            [
                run["engine"],
                run["model"],
                "pass" if gates.get("pass") else "fail",
                frame.get("pass", 0),
                frame.get("fail", 0),
                frame.get("inconclusive", 0),
                _fmt(gates.get("json_valid_rate", 0.0)),
                "yes" if disqualified.get("hit") else "no",
            ]
        )
    lines = ["## Gates", ""]
    if not rows:
        lines.append(
            "_No gate (smoke) data recorded for these runs; "
            "gate pass/fail status is unavailable._"
        )
        lines.append("")
    lines.extend(_table(headers, rows))
    lines.append("")
    return lines


def _closed_loop_section(runs: list[dict]) -> list[str]:
    headers = [
        "engine",
        "model",
        "shape",
        "N",
        "n",
        "valid",
        "E2E p50 ms",
        "E2E p95 ms",
        "E2E p99 ms",
        "TTFT p50 ms",
        "TTFT p95 ms",
        "TPOT p50 ms",
        "ITL p95 ms",
        "stalls>1s",
        "goodput",
        "ratio",
        "err %",
        "flags",
    ]
    rows = []
    unsupported = []
    for run in runs:
        itl: dict[str, dict] = {}
        for row in run["requests"]:
            if not isinstance(row.get("itl"), dict):
                continue
            bucket = itl.setdefault(row.get("shape"), {"p95": 0.0, "stalls": 0})
            bucket["p95"] = max(bucket["p95"], float(row["itl"].get("p95", 0.0)))
            bucket["stalls"] += int(row["itl"].get("gt_1s", 0))
        for cell in run["summary"].get("cells") or []:
            if not isinstance(cell, dict):
                continue
            shape = cell.get("shape")
            if cell.get("unsupported"):
                unsupported.append(
                    [run["engine"], run["model"], shape, cell.get("concurrency", ""), cell["unsupported"]]
                )
                continue
            if cell.get("rate") is not None or cell.get("kind") in ("storm", "mixed"):
                continue
            if cell.get("n_total", 0) <= 0:
                continue
            percentiles = cell.get("percentiles") or {}
            e2e = _cell_pct(cell)
            ttft = percentiles.get("ttft_ms") or {}
            tpot = percentiles.get("tpot_ms") or {}
            cell_itl = cell.get("itl")
            if isinstance(cell_itl, dict):
                itl_p95_ms = float(cell_itl.get("p95_ms", 0.0))
                itl_stalls = int(cell_itl.get("stalls_gt_1s", 0))
            else:
                shape_itl = itl.get(shape, {"p95": 0.0, "stalls": 0})
                itl_p95_ms = shape_itl["p95"] * 1000.0
                itl_stalls = shape_itl["stalls"]
            flags = cell.get("flags") or {}
            flag_text = (
                ",".join(
                    name
                    for name in ("gpu_contended", "client_overloaded", "usage_missing")
                    if flags.get(name)
                )
                or "-"
            )
            rows.append(
                [
                    run["engine"],
                    run["model"],
                    shape,
                    cell.get("concurrency", "-"),
                    cell.get("n_total", 0),
                    cell.get("n_valid", 0),
                    _fmt(e2e.get("p50", 0.0)),
                    _fmt(e2e.get("p95", 0.0)),
                    _fmt(e2e.get("p99", 0.0)),
                    _fmt(ttft.get("p50", 0.0)),
                    _fmt(ttft.get("p95", 0.0)),
                    _fmt(tpot.get("p50", 0.0)),
                    _fmt(itl_p95_ms),
                    itl_stalls,
                    _fmt(cell.get("goodput", 0.0)),
                    _fmt(cell.get("goodput_ratio", 0.0)),
                    _pct(cell.get("error_rate", 0.0)),
                    flag_text,
                ]
            )
    lines = ["## Closed-loop", ""]
    if rows:
        lines.extend(_table(headers, rows))
    else:
        lines.append("_No closed-loop cells recorded._")
    lines.append("")
    if unsupported:
        lines.append("### Unsupported / capability misses")
        lines.append("")
        lines.extend(
            _table(["engine", "model", "shape", "N", "reason"], unsupported)
        )
        lines.append("")
    return lines


def _ramp_section(runs: list[dict]) -> list[str]:
    lines = ["## Ramp", ""]
    found = False
    for run in runs:
        cells = [
            cell
            for cell in run["summary"].get("cells") or []
            if isinstance(cell, dict) and cell.get("rate") is not None
        ]
        reason = run["summary"].get("auto_stop_reason")
        if not cells and reason is None:
            continue
        found = True
        lines.append(f"### {run['engine']} / {run['model']}")
        lines.append("")
        rows = []
        for cell in cells:
            rows.append(
                [
                    cell.get("rate"),
                    cell.get("n_total", 0),
                    cell.get("n_valid", 0),
                    _fmt(cell.get("goodput", 0.0)),
                    _fmt(cell.get("goodput_ratio", 0.0)),
                    _fmt(_cell_pct(cell).get("p99", 0.0)),
                    _pct(cell.get("error_rate", 0.0)),
                    "yes" if cell.get("passed") else "no",
                ]
            )
        if rows:
            lines.extend(
                _table(["rate", "n", "valid", "goodput", "ratio", "E2E p99 ms", "err %", "passed"], rows)
            )
            lines.append("")
        knee = run["summary"].get("knee_bracket")
        if knee:
            lines.append(f"Knee bracket: {knee[0]} - {knee[1]} req/s")
            lines.append("")
        stable_goodputs = [
            float(cell.get("goodput", 0.0)) for cell in cells if cell.get("passed")
        ]
        if stable_goodputs:
            lines.append(f"MSG (max stable goodput): {max(stable_goodputs):.2f} req/s")
            lines.append("")
        if reason:
            lines.append(f"Auto-stop: {reason}")
            lines.append("")
        baseline = run["summary"].get("baseline")
        if isinstance(baseline, dict):
            base_p50 = _cell_pct(baseline).get("p50", 0.0)
            lines.append(f"Baseline E2E p50: {_fmt(base_p50)} ms")
            lines.append("")
    if not found:
        lines.append("_No ramp runs recorded._")
        lines.append("")
    return lines


def _storm_section(runs: list[dict]) -> list[str]:
    lines = ["## Storm", ""]
    found = False
    for run in runs:
        storm = run["summary"].get("storm")
        if not isinstance(storm, dict):
            continue
        found = True
        lines.append(f"### {run['engine']} / {run['model']}")
        lines.append("")
        lines.append(
            f"Baseline {storm.get('baseline_rps', '?')} req/s; burst of "
            f"{storm.get('burst_count', '?')} alarms over {storm.get('burst_window_s', '?')} s."
        )
        lines.append("")
        rows = []
        for cell in run["summary"].get("cells") or []:
            rows.append(
                [
                    cell.get("shape"),
                    cell.get("n_total", 0),
                    cell.get("n_valid", 0),
                    _fmt(_cell_pct(cell).get("p99", 0.0)),
                    _pct(cell.get("error_rate", 0.0)),
                    _fmt(cell.get("goodput", 0.0)),
                ]
            )
        if rows:
            lines.extend(
                _table(["shape", "n", "valid", "peak-p99 E2E ms", "err %", "goodput"], rows)
            )
            lines.append("")
    if not found:
        lines.append("_No storm runs recorded._")
        lines.append("")
    return lines


def _mixed_section(runs: list[dict]) -> list[str]:
    lines = ["## Mixed", ""]
    found = False
    for run in runs:
        mixed = run["summary"].get("mixed")
        if not isinstance(mixed, dict):
            continue
        found = True
        lines.append(f"### {run['engine']} / {run['model']}")
        lines.append("")
        lines.append(
            f"A stream at {mixed.get('rate_a', '?')} req/s plus {mixed.get('heavy_shape', '?')} "
            f"every {mixed.get('heavy_every_s', '?')} s over {mixed.get('duration_s', '?')} s."
        )
        baseline = mixed.get("baseline")
        if isinstance(baseline, dict):
            base_p95 = _cell_pct(baseline).get("p95", 0.0)
            lines.append(f"Baseline A E2E p95: {_fmt(base_p95)} ms")
        hol_ratio = mixed.get("hol_interference_ratio")
        if isinstance(hol_ratio, (int, float)):
            lines.append(f"HOL interference ratio: {hol_ratio:.2f}x")
        lines.append("")
        rows = []
        for cell in run["summary"].get("cells") or []:
            rows.append(
                [
                    cell.get("shape"),
                    cell.get("n_total", 0),
                    cell.get("n_valid", 0),
                    _fmt(_cell_pct(cell).get("p95", 0.0)),
                    _pct(cell.get("error_rate", 0.0)),
                    _fmt(cell.get("goodput", 0.0)),
                ]
            )
        if rows:
            lines.extend(
                _table(["shape", "n", "valid", "E2E p95 ms", "err %", "goodput"], rows)
            )
            lines.append("")
    if not found:
        lines.append("_No mixed runs recorded._")
        lines.append("")
    return lines


def _soak_section(runs: list[dict]) -> list[str]:
    lines = ["## Soak", ""]
    found = False
    for run in runs:
        soak = run["summary"].get("soak")
        if not isinstance(soak, dict):
            continue
        found = True
        lines.append(f"### {run['engine']} / {run['model']}")
        lines.append("")
        lines.append(
            f"Duration {soak.get('duration_s', 0):.0f} s at A rate {soak.get('rate_a', '?')} req/s "
            f"plus {soak.get('heavy_shape', '?')} every {soak.get('heavy_every_s', '?')} s."
        )
        lines.append("")
        deciles = soak.get("deciles") or {}
        first = deciles.get("first") or {}
        last = deciles.get("last") or {}
        lines.extend(
            _table(
                ["decile", "n", "E2E p50 ms", "throughput req/s", "err %"],
                [
                    [
                        "first",
                        first.get("n", 0),
                        _fmt(first.get("e2e_p50_ms", 0.0)),
                        _fmt(first.get("throughput_rps", 0.0)),
                        _pct(first.get("error_rate", 0.0)),
                    ],
                    [
                        "last",
                        last.get("n", 0),
                        _fmt(last.get("e2e_p50_ms", 0.0)),
                        _fmt(last.get("throughput_rps", 0.0)),
                        _pct(last.get("error_rate", 0.0)),
                    ],
                ],
            )
        )
        lines.append("")
        drift = deciles.get("drift") or {}
        lines.append(
            f"Drift: E2E p50 {drift.get('e2e_p50_delta_ms', 0.0):+.1f} ms, "
            f"throughput {drift.get('throughput_delta_rps', 0.0):+.2f} req/s."
        )
        lines.append("")
        if soak.get("max_errors_exceeded"):
            lines.append(
                f"Max-errors threshold exceeded ({soak.get('errors', 0)} > {soak.get('max_errors', 0)})."
            )
            lines.append("")
    if not found:
        lines.append("_No soak runs recorded._")
        lines.append("")
    return lines


def _collect_engine_capacities(runs: list[dict]) -> dict[tuple[str, str], dict]:
    engines: dict[tuple[str, str], dict] = {}
    for run in runs:
        key = (run["engine"], run["model"])
        entry = engines.setdefault(
            key, {"loop": {}, "ramp": {}, "unsupported": [], "gates_failed": False}
        )
        gates = run["summary"].get("gates")
        if isinstance(gates, dict) and gates.get("pass") is False:
            entry["gates_failed"] = True
        for cell in run["summary"].get("cells") or []:
            if not isinstance(cell, dict):
                continue
            shape = cell.get("shape")
            if not shape:
                continue
            if cell.get("unsupported"):
                entry["unsupported"].append(f"{shape}: {cell['unsupported']}")
                continue
            if cell.get("n_valid", 0) <= 0:
                continue
            goodput = float(cell.get("goodput", 0.0))
            stable = (
                float(cell.get("error_rate", 1.0)) <= 0.02
                and float(cell.get("goodput_ratio", 0.0)) >= 0.85
            )
            if cell.get("rate") is not None:
                if cell.get("passed") and stable and shape == "A":
                    entry["ramp"][shape] = max(entry["ramp"].get(shape, 0.0), goodput)
                continue
            if stable:
                entry["loop"][shape] = max(entry["loop"].get(shape, 0.0), goodput)
    return engines


def _scorecard_section(
    runs: list[dict], weights_override: dict[str, float] | None
) -> list[str]:
    weights: dict[str, float] = {
        str(key): float(value) for key, value in (weights_override or {}).items()
    }
    if not weights:
        for run in runs:
            candidate = run["manifest"].get("weights")
            if isinstance(candidate, dict) and candidate:
                weights = {str(key): float(value) for key, value in candidate.items()}
                break
    lines = ["## Tier scorecard", ""]
    if not weights:
        lines.append("_No profile weights available; scorecard not ranked._")
        lines.append("")
        return lines

    engines = _collect_engine_capacities(runs)

    # First pass: compute raw capacity per (engine, model) and weight key.
    capacities_by_engine: dict[tuple[str, str], dict[str, float]] = {}
    max_cap: dict[str, dict[str, float]] = {}
    for (engine, model), entry in sorted(engines.items()):
        capacities: dict[str, float] = {}
        for weight_key in weights:
            if weight_key in entry["ramp"]:
                capacities[weight_key] = entry["ramp"][weight_key]
            elif weight_key in entry["loop"]:
                capacities[weight_key] = entry["loop"][weight_key]
            elif weight_key == "D":
                # Profile weights may use the D family alias while cells are
                # keyed by the concrete shape (D16/D50); fold them together.
                d_shapes = [
                    shape
                    for shape in {*entry["ramp"], *entry["loop"]}
                    if shape.startswith("D")
                ]
                if d_shapes:
                    capacities[weight_key] = max(
                        entry["ramp"].get(shape, entry["loop"].get(shape, 0.0))
                        for shape in d_shapes
                    )
        capacities_by_engine[(engine, model)] = capacities
        model_max = max_cap.setdefault(model, {})
        for weight_key, capacity in capacities.items():
            model_max[weight_key] = max(model_max.get(weight_key, 0.0), capacity)

    # Second/third pass: normalize against best engine for the same model class.
    total_weight = sum(weights.values())
    ranked: list[dict] = []
    others: list[tuple[dict, str]] = []
    for (engine, model), entry in sorted(engines.items()):
        capacities = capacities_by_engine[(engine, model)]
        model_max = max_cap.get(model, {})
        covered = sum(weights[weight_key] for weight_key in capacities)
        coverage = covered / total_weight if total_weight > 0 else 0.0
        if covered > 0:
            weighted_sum = 0.0
            for weight_key, capacity in capacities.items():
                best_for_shape = model_max.get(weight_key, 0.0)
                shape_score = capacity / best_for_shape if best_for_shape > 0 else 0.0
                weighted_sum += weights[weight_key] * shape_score
            score = weighted_sum / covered
        else:
            score = 0.0
        row = {
            "engine": engine,
            "model": model,
            "coverage": coverage,
            "score": score,
        }
        if entry["gates_failed"]:
            others.append((row, "gate failure (see Gates)"))
        elif coverage < _COVERAGE_RANK_THRESHOLD:
            others.append((row, f"coverage {coverage:.0%} < 80%"))
        else:
            ranked.append(row)
        for note in sorted(set(entry["unsupported"])):
            lines.append(f"- {engine} / {model}: {note} (excluded from ranking, never zero)")

    ranked.sort(key=lambda row: (row["score"], row["coverage"]), reverse=True)
    if ranked:
        lines.extend(
            _table(
                ["rank", "engine", "model", "weighted score", "coverage"],
                [
                    [
                        index + 1,
                        row["engine"],
                        row["model"],
                        _fmt(row["score"]),
                        _pct(row["coverage"]),
                    ]
                    for index, row in enumerate(ranked)
                ],
            )
        )
        lines.append("")
    for row, reason in others:
        lines.append(f"- {row['engine']} / {row['model']}: not ranked ({reason})")
    if not ranked and not others:
        lines.append("_No measured shapes to rank._")
    lines.append("")
    return lines


def _iris_capacity_section(runs: list[dict]) -> list[str]:
    engines = _collect_engine_capacities(runs)
    rows = []
    for (engine, model), entry in sorted(engines.items()):
        a_cap = entry["ramp"].get("A", entry["loop"].get("A"))
        c_cap = max(
            (
                entry["loop"][shape]
                for shape in ("C-video", "C-images")
                if shape in entry["loop"]
            ),
            default=None,
        )
        d_cap = max(
            (
                entry["loop"][shape]
                for shape in entry["loop"]
                if shape.startswith("D")
            ),
            default=None,
        )
        if a_cap is None and c_cap is None and d_cap is None:
            continue
        rows.append(
            [
                engine,
                model,
                _fmt(c_cap * 4.0) if c_cap is not None else "-",
                _fmt(a_cap * 60.0) if a_cap is not None else "-",
                _fmt(d_cap * 60.0) if d_cap is not None else "-",
            ]
        )
    lines = ["## IRIS capacity translation", ""]
    if rows:
        lines.extend(
            _table(
                [
                    "engine",
                    "model",
                    "proactive cameras (C*4s)",
                    "alarm checks/min (A*60s)",
                    "chat turns/min (D*60s)",
                ],
                rows,
            )
        )
    else:
        lines.append("_No stable capacity figures available._")
    lines.append("")
    return lines


def _write_summary_csv(out_dir: Path, runs: list[dict]) -> Path:
    path = out_dir / "summary.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_SUMMARY_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for run in runs:
            for cell in run["summary"].get("cells") or []:
                if not isinstance(cell, dict):
                    continue
                percentiles = cell.get("percentiles") or {}
                e2e = _cell_pct(cell)
                ttft = percentiles.get("ttft_ms") or {}
                writer.writerow(
                    {
                        "run_dir": str(run["dir"]),
                        "engine": run["engine"],
                        "model": run["model"],
                        "command": run["manifest"].get("command", ""),
                        "shape": cell.get("shape", ""),
                        "concurrency": cell.get("concurrency", ""),
                        "rate": cell.get("rate", ""),
                        "n_total": cell.get("n_total", 0),
                        "n_valid": cell.get("n_valid", 0),
                        "error_rate": cell.get("error_rate", ""),
                        "goodput": cell.get("goodput", ""),
                        "goodput_ratio": cell.get("goodput_ratio", ""),
                        "e2e_p50_ms": e2e.get("p50", ""),
                        "e2e_p95_ms": e2e.get("p95", ""),
                        "e2e_p99_ms": e2e.get("p99", ""),
                        "ttft_p50_ms": ttft.get("p50", ""),
                        "unsupported": cell.get("unsupported", ""),
                    }
                )
    return path


def _curve_rows(runs: list[dict]) -> list[dict]:
    rows = []
    for run in runs:
        for cell in run["summary"].get("cells") or []:
            if not isinstance(cell, dict):
                continue
            if cell.get("rate") is not None:
                kind, x = "ramp", cell["rate"]
            elif cell.get("concurrency") is not None:
                kind, x = "concurrency", cell["concurrency"]
            else:
                continue
            if cell.get("n_total", 0) <= 0:
                continue
            rows.append(
                {
                    "run_dir": str(run["dir"]),
                    "engine": run["engine"],
                    "model": run["model"],
                    "kind": kind,
                    "shape": cell.get("shape", ""),
                    "x": x,
                    "n_total": cell.get("n_total", 0),
                    "n_valid": cell.get("n_valid", 0),
                    "goodput": float(cell.get("goodput", 0.0)),
                    "goodput_ratio": float(cell.get("goodput_ratio", 0.0)),
                    "error_rate": float(cell.get("error_rate", 0.0)),
                    "e2e_p95_ms": float(_cell_pct(cell).get("p95", 0.0)),
                }
            )
    return rows


def _write_curves_csv(out_dir: Path, runs: list[dict]) -> list[dict]:
    rows = _curve_rows(runs)
    path = out_dir / "curves.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_CURVE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def _write_optional_png(out_dir: Path, curve_rows: list[dict]) -> Path | None:
    try:
        import matplotlib
    except ImportError:
        return None
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ramp_rows = [row for row in curve_rows if row["kind"] == "ramp"]
    points = ramp_rows or [row for row in curve_rows if row["kind"] == "concurrency"]
    if not points:
        return None
    figure, axis = plt.subplots()
    for key in sorted({(row["engine"], row["model"]) for row in points}):
        series = sorted(
            (row["x"], row["e2e_p95_ms"])
            for row in points
            if (row["engine"], row["model"]) == key
        )
        axis.plot(
            [x for x, _ in series],
            [y for _, y in series],
            marker="o",
            label=f"{key[0]}/{key[1]}",
        )
    axis.set_xlabel("rate (req/s) or concurrency")
    axis.set_ylabel("E2E p95 (ms)")
    axis.legend()
    path = out_dir / "curves.png"
    figure.savefig(path)
    plt.close(figure)
    return path


def _write_report_md(
    out_dir: Path, runs: list[dict], weights_override: dict[str, float] | None
) -> Path:
    lines = ["# VLM Serving Benchmark Report", ""]
    lines.append(f"Runs aggregated: {len(runs)}")
    lines.append("")
    for run in runs:
        manifest = run["manifest"]
        gpu_peak = max(
            (
                float((row.get("gpu") or {}).get("util_percent", 0.0))
                for row in run["telemetry"]
            ),
            default=0.0,
        )
        telemetry_note = (
            f" — GPU util peak {gpu_peak:.0f}%" if run["telemetry"] else ""
        )
        lines.append(
            f"- `{run['dir']}` — {run['engine']} / {run['model']} — "
            f"command: {manifest.get('command', 'unknown')} — seed {manifest.get('seed', '?')}"
            f"{telemetry_note}"
        )
    lines.append("")
    lines.extend(_gates_section(runs))
    lines.extend(_closed_loop_section(runs))
    lines.extend(_ramp_section(runs))
    lines.extend(_storm_section(runs))
    lines.extend(_mixed_section(runs))
    lines.extend(_soak_section(runs))
    lines.extend(_scorecard_section(runs, weights_override))
    lines.extend(_iris_capacity_section(runs))
    path = out_dir / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def render_report(
    run_dirs: list[Path],
    out_path: Path | None = None,
    weights_override: dict[str, float] | None = None,
) -> Path:
    runs = _load_runs([Path(run_dir) for run_dir in run_dirs])
    if out_path is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%SZ")
        out_dir = Path("results") / f"report-{stamp}"
    else:
        out_dir = Path(out_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_md = _write_report_md(out_dir, runs, weights_override)
    _write_summary_csv(out_dir, runs)
    curve_rows = _write_curves_csv(out_dir, runs)
    _write_optional_png(out_dir, curve_rows)
    return report_md