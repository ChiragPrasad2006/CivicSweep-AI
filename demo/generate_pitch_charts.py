"""Pitch-deck benchmark charts for the CivicSweep-AI Saturday demo.

Renders two dark-mode, 300-DPI PNGs into ``outputs/pitch_charts/``:

1. ``routing_comparison.png`` - Fixed Municipal Route vs CivicSweep Dynamic
   CVRP across distance, fuel, critical clear time and SLA compliance.
2. ``system_latency_architecture.png`` - measured per-frame vs event-triggered
   latencies of the vision -> ANPR -> routing pipeline.

Run with::

    D:\\MLops\\.venv\\Scripts\\python.exe -m demo.generate_pitch_charts
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = ROOT / "outputs"
BENCHMARK_JSON = OUTPUTS_DIR / "phase4_routing_benchmark.json"
PITCH_CHART_DIR = OUTPUTS_DIR / "pitch_charts"

ROUTING_CHART = PITCH_CHART_DIR / "routing_comparison.png"
LATENCY_CHART = PITCH_CHART_DIR / "system_latency_architecture.png"

# --- Dark theme palette -------------------------------------------------
BG = "#0b1120"
PANEL = "#111a2e"
GRID = "#1e293b"
TEXT = "#e2e8f0"
MUTED = "#94a3b8"
FIXED_COLOR = "#64748b"
DYNAMIC_COLOR = "#22d3ee"
ACCENT = "#fb7185"
GREEN = "#34d399"
AMBER = "#fbbf24"
BLUE = "#60a5fa"

DPI = 300

# --- Measured Phase 1/2/3 latencies (RTX 5060 Ti) -----------------------
# Source: models/trained/PHASE1_REPORT.md (YOLO forward passes) plus the
# measured privacy-masking and OR-Tools solve times from the Phase 2/3 runs.
LATENCY_STAGES: list[dict[str, Any]] = [
    {
        "label": "Waste YOLO26-S\n(per frame)",
        "ms": 20.75,
        "kind": "per-frame",
        "detail": "48.2 FPS",
    },
    {
        "label": "Plate YOLO26-N\n(per frame)",
        "ms": 25.26,
        "kind": "per-frame",
        "detail": "39.6 FPS",
    },
    {
        "label": "DPDP Privacy\nMasking",
        "ms": 140.6,
        "kind": "per-incident",
        "detail": "per incident",
    },
    {
        "label": "OR-Tools CVRP\nSolve",
        "ms": 50.0,
        "kind": "per-incident",
        "detail": "per incident",
    },
]


def _apply_dark_style() -> None:
    """Configure matplotlib for the dark pitch-deck theme."""
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "savefig.facecolor": BG,
            "axes.facecolor": PANEL,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT,
            "axes.titlecolor": TEXT,
            "text.color": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "grid.color": GRID,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "figure.autolayout": False,
        }
    )


def load_benchmark(path: Optional[Path] = None) -> dict[str, Any]:
    """Load the Phase 4 routing benchmark JSON (falling back to measured values)."""
    benchmark_path = Path(path) if path is not None else BENCHMARK_JSON
    if benchmark_path.exists():
        return json.loads(benchmark_path.read_text(encoding="utf-8"))
    # Documented fallback so the charts can still be produced on a fresh clone.
    return {
        "fixed_total_distance_km": 100.33,
        "dynamic_total_distance_km": 61.15,
        "distance_reduction_pct": 39.05,
        "fixed_fuel_litres": 28.67,
        "dynamic_fuel_litres": 17.47,
        "fuel_saved_litres": 11.19,
        "fuel_saved_pct": 39.05,
        "fixed_avg_critical_clear_min": 33.2,
        "dynamic_avg_critical_clear_min": 12.4,
        "critical_time_saved_pct": 62.63,
        "fixed_critical_within_60min_pct": 66.7,
        "dynamic_critical_within_60min_pct": 100.0,
        "unnecessary_stops_avoided": 3,
    }


def _fmt_pct(value: float) -> str:
    return f"{value:.1f}%"


def render_routing_comparison(benchmark: dict[str, Any], out_path: Path) -> Path:
    """Render the fixed-vs-dynamic routing comparison chart."""
    _apply_dark_style()

    metrics = [
        {
            "title": "Total Distance",
            "unit": "km",
            "fixed": float(benchmark["fixed_total_distance_km"]),
            "dynamic": float(benchmark["dynamic_total_distance_km"]),
            "gain": f"-{float(benchmark['distance_reduction_pct']):.1f}%",
            "better_lower": True,
        },
        {
            "title": "Fuel Consumed",
            "unit": "L",
            "fixed": float(benchmark["fixed_fuel_litres"]),
            "dynamic": float(benchmark["dynamic_fuel_litres"]),
            "gain": f"-{float(benchmark['fuel_saved_pct']):.1f}%",
            "better_lower": True,
        },
        {
            "title": "Avg Critical Clear Time",
            "unit": "min",
            "fixed": float(benchmark["fixed_avg_critical_clear_min"]),
            "dynamic": float(benchmark["dynamic_avg_critical_clear_min"]),
            "gain": f"-{float(benchmark['critical_time_saved_pct']):.1f}%",
            "better_lower": True,
        },
        {
            "title": "60-Min Critical SLA",
            "unit": "%",
            "fixed": float(benchmark["fixed_critical_within_60min_pct"]),
            "dynamic": float(benchmark["dynamic_critical_within_60min_pct"]),
            "gain": "100% SLA",
            "better_lower": False,
        },
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.8), dpi=DPI)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.84, bottom=0.19, hspace=0.62, wspace=0.28)

    for ax, metric in zip(axes.flat, metrics):
        values = [metric["fixed"], metric["dynamic"]]
        colors = [FIXED_COLOR, DYNAMIC_COLOR]
        bars = ax.bar(
            ["Fixed\nMunicipal", "CivicSweep\nDynamic"],
            values,
            color=colors,
            width=0.58,
            edgecolor="none",
            zorder=3,
        )
        ax.set_title(metric["title"], pad=10, fontweight="bold", loc="left")
        ax.grid(axis="y", zorder=0)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

        top = max(values) if max(values) > 0 else 1.0
        ax.set_ylim(0, top * 1.34)
        for bar, value in zip(bars, values):
            label = f"{value:.1f} {metric['unit']}"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + top * 0.05,
                label,
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
                color=TEXT,
            )

        ax.text(
            1.0,
            1.015,
            metric["gain"],
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color=GREEN,
            bbox={
                "boxstyle": "round,pad=0.35",
                "facecolor": "#052e2b",
                "edgecolor": GREEN,
                "linewidth": 0.8,
                "alpha": 0.9,
            },
            zorder=4,
        )
        if metric["unit"] == "%":
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:.0f}%"))

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=FIXED_COLOR, label="Fixed Municipal Route"),
        plt.Rectangle((0, 0), 1, 1, color=DYNAMIC_COLOR, label="CivicSweep Dynamic CVRP"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.915),
        ncol=2,
        frameon=False,
        labelcolor=TEXT,
    )
    fig.suptitle(
        "CivicSweep-AI  |  Fixed Municipal Sweep vs. Severity-Priority Dynamic Dispatch",
        fontsize=15,
        fontweight="bold",
        color=TEXT,
        y=0.975,
    )
    fig.text(
        0.5,
        0.035,
        "8-zone Bengaluru BBMP shift  ·  2 x 2500 kg compactors  ·  mid-shift critical dump at Silk Board",
        ha="center",
        fontsize=9,
        color=MUTED,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI, facecolor=BG)
    plt.close(fig)
    return out_path


def render_latency_architecture(out_path: Path) -> Path:
    """Render the measured system-latency architecture chart."""
    _apply_dark_style()

    labels = [stage["label"] for stage in LATENCY_STAGES]
    values = [float(stage["ms"]) for stage in LATENCY_STAGES]
    kinds = [stage["kind"] for stage in LATENCY_STAGES]
    details = [stage["detail"] for stage in LATENCY_STAGES]
    colors = [
        BLUE if kind == "per-frame" else AMBER for kind in kinds
    ]

    fig, ax = plt.subplots(figsize=(11, 5.4), dpi=DPI)
    fig.subplots_adjust(left=0.24, right=0.96, top=0.80, bottom=0.21)

    y_positions = list(range(len(labels)))[::-1]
    bars = ax.barh(
        y_positions,
        values,
        height=0.56,
        color=colors,
        edgecolor="none",
        zorder=3,
    )
    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("Latency (milliseconds, lower is better)", labelpad=10)
    ax.grid(axis="x", zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    max_value = max(values)
    ax.set_xlim(0, max_value * 1.30)
    for bar, value, detail in zip(bars, values, details):
        ax.text(
            bar.get_width() + max_value * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.2f} ms" if value != 50.0 else "< 50 ms",
            va="center",
            ha="left",
            fontsize=10,
            fontweight="bold",
            color=TEXT,
        )
        ax.text(
            bar.get_width() + max_value * 0.02,
            bar.get_y() + bar.get_height() / 2 - 0.30,
            detail,
            va="center",
            ha="left",
            fontsize=8.5,
            color=MUTED,
        )

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=BLUE, label="Per-frame (runs on every video frame)"),
        plt.Rectangle((0, 0), 1, 1, color=AMBER, label="Event-triggered (runs once per incident)"),
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.16),
        ncol=2,
        frameon=False,
        labelcolor=TEXT,
    )
    ax.set_title(
        "CivicSweep-AI  |  Measured Pipeline Latency on RTX 5060 Ti (8 GB)",
        fontsize=15,
        fontweight="bold",
        color=TEXT,
        pad=46,
    )
    fig.text(
        0.5,
        0.035,
        "Vision + ANPR stay in the real-time loop  ·  privacy masking and OR-Tools rerouting fire once per detected incident",
        ha="center",
        fontsize=9,
        color=MUTED,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI, facecolor=BG)
    plt.close(fig)
    return out_path


def generate_all(
    benchmark_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
) -> dict[str, Path]:
    """Generate both pitch charts and return their paths."""
    out_dir = Path(output_dir) if output_dir is not None else PITCH_CHART_DIR
    benchmark = load_benchmark(benchmark_path)
    routing = render_routing_comparison(
        benchmark, out_dir / "routing_comparison.png"
    )
    latency = render_latency_architecture(out_dir / "system_latency_architecture.png")
    return {"routing_comparison": routing, "system_latency_architecture": latency}


def main(args: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate the CivicSweep-AI Saturday pitch charts"
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        default=str(BENCHMARK_JSON),
        help="Path to phase4_routing_benchmark.json",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PITCH_CHART_DIR),
        help="Directory for the generated PNG charts",
    )
    parsed = parser.parse_args(args)

    paths = generate_all(
        benchmark_path=Path(parsed.benchmark),
        output_dir=Path(parsed.output_dir),
    )
    for name, path in paths.items():
        size = path.stat().st_size if path.exists() else 0
        print(f"{name}: {path} ({size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
