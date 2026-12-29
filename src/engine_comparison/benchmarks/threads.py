"""Time the taxi query with 1, 2, 4, 8 and all cores.

Usage:
    uv run python -m engine_comparison.benchmarks.threads
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from statistics import median

from engine_comparison.benchmarks.report import console
from engine_comparison.benchmarks.tabular import (
    ENGINES,
    VERSIONS,
    time_engines,
    with_threads,
)
from engine_comparison.constants import DEFAULT_BENCHMARK_RUNS, THREADS_JSON_OUTPUT
from engine_comparison.data.loader import describe_trips, load_nyc_taxi, trips_pattern


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Time the taxi query with 1, 2, 4, 8 and all cores."
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=DEFAULT_BENCHMARK_RUNS,
        help="runs of each engine, the median counts (default: %(default)s)",
    )
    args = parser.parse_args()

    trip_files, zones_path = load_nyc_taxi()
    cores = os.cpu_count() or 1
    threads = [n for n in (1, 2, 4, 8) if n < cores] + [cores]

    seconds: dict[str, list[float]] = {engine: [] for engine in ENGINES}
    cores_in_use: dict[str, list[float]] = {engine: [] for engine in ENGINES}
    for n in threads:
        console.print(f"\n{n} of {cores} threads")
        runs, used = with_threads(
            n, time_engines, trips_pattern(), str(zones_path), args.runs
        )
        for engine in ENGINES:
            seconds[engine].append(round(median(runs[engine]), 3))
            cores_in_use[engine].append(round(used[engine], 1))

    report = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "rows": describe_trips(trip_files)["rows"],
        "runs": args.runs,
        "versions": VERSIONS,
        "threads": threads,
        "seconds": seconds,
        "cores_in_use": cores_in_use,
    }
    THREADS_JSON_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    THREADS_JSON_OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    console.print(f"\nResults: {THREADS_JSON_OUTPUT}")


if __name__ == "__main__":
    main()
