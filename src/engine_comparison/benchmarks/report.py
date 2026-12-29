"""Result files, tables and bar charts of the benchmarks.

A result file holds one benchmark run. The Python scripts and the Rust program
write the same keys. Only the Python scripts add the versions and the seconds
of every single run.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from statistics import median

import matplotlib
import matplotlib.pyplot as plt
from rich.console import Console
from rich.table import Table

matplotlib.use("Agg")  # draw into a file, open no window

console = Console()

# The name of the timed job in the result files.
OPERATIONS = {"tabular": "ETL Pipeline", "multimodal": "Total Pipeline"}


def save_json(
    path: Path,
    benchmark: str,
    dataset: dict,
    run_seconds: dict[str, list[float]],
    versions: dict[str, str],
    threads: int | None = None,
) -> dict:
    """Write the result file of one run and return its content."""
    cores = os.cpu_count()
    report = {
        "benchmark": benchmark,
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset": dataset,
        "cpu_cores": cores,
        "threads": threads or cores,
        "versions": versions,
        "results": {
            engine: {OPERATIONS[benchmark]: round(median(seconds), 4)}
            for engine, seconds in run_seconds.items()
        },
        "run_seconds": {
            engine: [round(s, 4) for s in seconds]
            for engine, seconds in run_seconds.items()
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    console.print(f"Results: {path}")
    return report


def medians(report: dict) -> dict[str, float]:
    """Seconds of each engine in one result file."""
    return {
        engine: result[OPERATIONS[report["benchmark"]]]
        for engine, result in report["results"].items()
    }


def print_runs(engine: str, seconds: list[float], cores: float | None = None) -> None:
    """Print the seconds of every run. The first run is often slower than the others."""
    used = f", {cores:.1f} cores in use" if cores else ""
    console.print(f"  {engine}: {'  '.join(f'{s:.2f}' for s in seconds)} s{used}")


def print_table(title: str, *reports: dict) -> None:
    """Print one row for each engine.

    The first engine of the first report is the baseline. Only engines of the same
    run get a factor, because another run had another day and another load.
    """
    table = Table(title=title, title_justify="left")
    table.add_column("Engine")
    table.add_column("Version")
    table.add_column("Measured on")
    table.add_column("Seconds", justify="right")
    table.add_column("Times faster", justify="right")

    baseline = next(iter(medians(reports[0]).values()))
    for report in reports:
        for engine, seconds in medians(report).items():
            table.add_row(
                engine,
                report.get("versions", {}).get(engine, ""),
                report["timestamp"][:10],
                f"{seconds:.2f}",
                f"{baseline / seconds:.1f}×" if report is reports[0] else "",
            )
    console.print(table)


def save_chart(title: str, path: Path, *reports: dict) -> None:
    """Draw one bar for each engine."""
    seconds = {
        engine: value for report in reports for engine, value in medians(report).items()
    }
    fig, ax = plt.subplots(figsize=(9, 1 + 0.5 * len(seconds)))
    bars = ax.barh(list(seconds), list(seconds.values()), color="#3b6ea5")
    ax.bar_label(bars, fmt="%.2f s", padding=4)
    ax.invert_yaxis()  # the first engine on top
    ax.margins(x=0.12)
    ax.set_title(title, loc="left")
    ax.set_xlabel("seconds, median of all runs")
    ax.spines[["top", "right"]].set_visible(False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    console.print(f"Chart: {path}")
