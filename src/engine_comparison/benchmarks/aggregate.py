"""Show the results of the Python and the Rust benchmarks together.

Reads the result files in benchmarks/, prints one table for each job and draws one
chart for each. Stops when the files of a job come from different data.

Usage:
    uv run python -m engine_comparison.benchmarks.aggregate
"""

from __future__ import annotations

import json
from pathlib import Path

from engine_comparison.benchmarks.report import console, print_table, save_chart
from engine_comparison.constants import (
    COMBINED_MULTIMODAL_CHART,
    COMBINED_TABULAR_CHART,
    MULTIMODAL_JSON_OUTPUT,
    RUST_MULTIMODAL_JSON_OUTPUT,
    RUST_TABULAR_JSON_OUTPUT,
    TABULAR_JSON_OUTPUT,
)


def load_reports(paths: list[Path], size: str) -> list[dict]:
    """Read the files that exist. Their data must have the same size (rows or images)."""
    found = {path: json.loads(path.read_text()) for path in paths if path.exists()}
    sizes = {path: report["dataset"][size] for path, report in found.items()}
    if len(set(sizes.values())) > 1:
        lines = [f"  {path}: {n:,} {size}" for path, n in sizes.items()]
        raise SystemExit("\n".join(["These runs used different data:", *lines]))
    return list(found.values())


def main() -> None:
    jobs = [
        (
            "Taxi query",
            [TABULAR_JSON_OUTPUT, RUST_TABULAR_JSON_OUTPUT],
            "rows",
            COMBINED_TABULAR_CHART,
        ),
        (
            "Image job",
            [MULTIMODAL_JSON_OUTPUT, RUST_MULTIMODAL_JSON_OUTPUT],
            "images",
            COMBINED_MULTIMODAL_CHART,
        ),
    ]
    for name, paths, size, chart in jobs:
        reports = load_reports(paths, size)
        if not reports:
            console.print(f"{name}: no results yet, run `make bench` first.")
            continue
        title = f"{name}, {reports[0]['dataset'][size]:,} {size}"
        print_table(title, *reports)
        save_chart(title, chart, *reports)


if __name__ == "__main__":
    main()
