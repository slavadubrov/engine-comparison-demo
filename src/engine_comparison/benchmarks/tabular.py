"""Time one query over the New York taxi trips of a year in four engines.

Pandas, Polars, DataFusion and Daft do the same work: read the Parquet files and
the zone CSV, keep trips with fare_amount > 10, join the zones, sum the revenue by
borough and zone, return the 20 zones with the highest revenue. The timer starts
before an engine opens the files. The script reports the median of --runs runs and
stops with an error when one engine returns other rows than Pandas.

Usage:
    uv run python -m engine_comparison.benchmarks.tabular
    uv run python -m engine_comparison.benchmarks.tabular --runs 5
    uv run python -m engine_comparison.benchmarks.tabular --threads 2
"""

from __future__ import annotations

import argparse
import gc
import glob
import multiprocessing
import os
import platform
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from typing import Any

import daft
import pandas as pd
import polars as pl
import pyarrow as pa
from daft import col
from datafusion import SessionConfig, SessionContext

from engine_comparison.benchmarks.report import (
    console,
    print_runs,
    print_table,
    save_chart,
    save_json,
)
from engine_comparison.constants import (
    DEFAULT_BENCHMARK_RUNS,
    DEFAULT_TAXI_YEAR,
    TABULAR_CHART_OUTPUT,
    TABULAR_JSON_OUTPUT,
)
from engine_comparison.data.loader import describe_trips, load_nyc_taxi, trips_pattern


def timeit(fn: Callable[[], Any], n_runs: int) -> tuple[list[float], Any]:
    """Run fn() n_runs times. Return the seconds of every run and the last result."""
    seconds = []
    result = None
    for _ in range(n_runs):
        gc.collect()
        start = time.perf_counter()
        result = fn()
        seconds.append(time.perf_counter() - start)
    return seconds, result


# ---------------------------------------------------------------------------
# The timed query
# ---------------------------------------------------------------------------
# To time your own query, replace the body of job() in the four functions and
# change the two lists. Read the files inside job(), so that the timer counts it.
# check_results() then compares the columns of RESULT_COLUMNS between the engines.

TRIP_COLUMNS = ["PULocationID", "fare_amount", "total_amount", "tip_amount"]
RESULT_COLUMNS = ["Borough", "Zone", "revenue", "trips", "avg_tip"]

# DataFusion divides a query into this many parts: one for each core, or --threads.
datafusion_config = SessionConfig()


def bench_pandas(trips_glob: str, zones_path: str, n_runs: int):
    trip_files = sorted(glob.glob(trips_glob))

    def job():
        # Pandas has no query optimizer, so the script names the columns that the
        # query needs. The other engines find them in the query.
        df = pd.read_parquet(trip_files, columns=TRIP_COLUMNS)
        # keep_default_na=False keeps the zone name "N/A" as text, as the others do.
        zones = pd.read_csv(zones_path, keep_default_na=False)
        merged = df[df["fare_amount"] > 10.0].merge(
            zones, left_on="PULocationID", right_on="LocationID", how="inner"
        )
        return (
            merged.groupby(["Borough", "Zone"], as_index=False)
            .agg(
                revenue=("total_amount", "sum"),
                trips=("total_amount", "size"),
                avg_tip=("tip_amount", "mean"),
            )
            .sort_values("revenue", ascending=False)
            .head(20)
        )

    seconds, result = timeit(job, n_runs)
    return seconds, pa.Table.from_pandas(result, preserve_index=False)


def bench_polars(trips_glob: str, zones_path: str, n_runs: int):
    def job():
        return (
            pl.scan_parquet(trips_glob)
            .filter(pl.col("fare_amount") > 10.0)
            .join(
                pl.scan_csv(zones_path),
                left_on="PULocationID",
                right_on="LocationID",
                how="inner",
            )
            .group_by("Borough", "Zone")
            .agg(
                pl.col("total_amount").sum().alias("revenue"),
                pl.len().alias("trips"),
                pl.col("tip_amount").mean().alias("avg_tip"),
            )
            .sort("revenue", descending=True)
            .head(20)
            .collect()
        )

    seconds, result = timeit(job, n_runs)
    return seconds, result.to_arrow()


def bench_datafusion(trips_glob: str, zones_path: str, n_runs: int):
    def job():
        ctx = SessionContext(datafusion_config)
        ctx.register_parquet("trips", trips_glob)
        ctx.register_csv("zones", zones_path)
        return ctx.sql("""
            SELECT z."Borough",
                   z."Zone",
                   SUM(t.total_amount) AS revenue,
                   COUNT(*)            AS trips,
                   AVG(t.tip_amount)   AS avg_tip
            FROM trips t
            INNER JOIN zones z ON t."PULocationID" = z."LocationID"
            WHERE t.fare_amount > 10.0
            GROUP BY z."Borough", z."Zone"
            ORDER BY revenue DESC
            LIMIT 20
        """).to_arrow_table()

    return timeit(job, n_runs)


def bench_daft(trips_glob: str, zones_path: str, n_runs: int):
    def job():
        return (
            daft.read_parquet(trips_glob)
            .where(col("fare_amount") > 10.0)
            .join(
                daft.read_csv(zones_path),
                left_on="PULocationID",
                right_on="LocationID",
            )
            .groupby("Borough", "Zone")
            .agg(
                col("total_amount").sum().alias("revenue"),
                col("total_amount").count().alias("trips"),
                col("tip_amount").mean().alias("avg_tip"),
            )
            .sort("revenue", desc=True)
            .limit(20)
            .collect()
        )

    seconds, result = timeit(job, n_runs)
    return seconds, result.to_arrow()


ENGINES = {
    "Pandas": bench_pandas,
    "Polars": bench_polars,
    "DataFusion": bench_datafusion,
    "Daft": bench_daft,
}
VERSIONS = {
    "Pandas": version("pandas"),
    "Polars": version("polars"),
    "DataFusion": version("datafusion"),
    "Daft": version("daft"),
    "PyArrow": version("pyarrow"),  # Pandas reads the Parquet files with it
    "Python": platform.python_version(),
}


# ---------------------------------------------------------------------------
# Run and check
# ---------------------------------------------------------------------------


def result_rows(table: pa.Table) -> list[tuple]:
    """The rows in their order, with numbers rounded to cents.

    The engines add the amounts in different orders, so the last digits differ.
    """
    return [
        tuple(round(v, 2) if isinstance(v, float) else v for v in row.values())
        for row in table.select(RESULT_COLUMNS).to_pylist()
    ]


def check_results(tables: dict[str, pa.Table]) -> None:
    """Stop if one engine returned other rows than Pandas."""
    expected = result_rows(tables["Pandas"])
    for engine, table in tables.items():
        rows = result_rows(table)
        if rows != expected:
            raise SystemExit(
                f"{engine} returned other rows than Pandas.\n"
                f"  Pandas: {expected[:3]} ...\n  {engine}: {rows[:3]} ..."
            )
    console.print(f"All engines returned the same {len(expected)} rows.")


def limit_threads(n: int) -> None:
    """Limit the engines in this process. with_threads() has already limited Polars."""
    if pl.thread_pool_size() != n:
        raise RuntimeError(f"Polars runs with {pl.thread_pool_size()} threads, not {n}")
    datafusion_config.with_target_partitions(n)
    daft.set_runner_native(num_threads=n)
    pa.set_cpu_count(n)  # Pandas reads the Parquet files with PyArrow
    pa.set_io_thread_count(n)


def with_threads(n: int, fn: Callable, *args):
    """Call fn in a new process, in which every engine uses at most n threads."""
    # Polars and the runtime of DataFusion read their limit only once, when they start.
    os.environ["POLARS_MAX_THREADS"] = os.environ["TOKIO_WORKER_THREADS"] = str(n)
    # Polars writes its memory settings to this variable. Daft in the new process would read
    # them too and run about 30% faster than with its own.
    os.environ.pop("_RJEM_MALLOC_CONF", None)
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(1, spawn, limit_threads, (n,)) as pool:
        return pool.submit(fn, *args).result()


def time_engines(
    trips_glob: str, zones_path: str, n_runs: int
) -> tuple[dict[str, list[float]], dict[str, float]]:
    """Time the query in all engines on the same files.

    Return the seconds of every run, and the number of cores that each engine used on
    average: the CPU time of all its threads divided by the elapsed time.
    """
    seconds, cores, tables = {}, {}, {}
    for engine, bench in ENGINES.items():
        start, cpu_start = time.perf_counter(), time.process_time()
        seconds[engine], tables[engine] = bench(trips_glob, zones_path, n_runs)
        cpu_seconds = time.process_time() - cpu_start
        cores[engine] = cpu_seconds / (time.perf_counter() - start)
        print_runs(engine, seconds[engine], cores[engine])
    check_results(tables)
    return seconds, cores


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Time one query over the taxi trips of a year in four engines."
    )
    parser.add_argument(
        "--year",
        type=int,
        default=DEFAULT_TAXI_YEAR,
        help="year of the taxi trips (default: %(default)s)",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=DEFAULT_BENCHMARK_RUNS,
        help="runs of each engine, the median counts (default: %(default)s)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        help="threads that each engine may use (default: one for each core)",
    )
    args = parser.parse_args()

    trip_files, zones_path = load_nyc_taxi(args.year)
    dataset = {
        "name": "NYC Yellow Taxi",
        "year": args.year,
        **describe_trips(trip_files),
        "runs": args.runs,
    }
    title = f"Taxi query, {dataset['rows']:,} trips, median of {args.runs} runs"
    console.print(f"\n{title}, {args.threads or os.cpu_count()} threads")

    inputs = (trips_pattern(args.year), str(zones_path), args.runs)
    if args.threads:
        seconds, _ = with_threads(args.threads, time_engines, *inputs)
    else:
        seconds, _ = time_engines(*inputs)
    report = save_json(
        TABULAR_JSON_OUTPUT, "tabular", dataset, seconds, VERSIONS, args.threads
    )
    save_chart(title, TABULAR_CHART_OUTPUT, report)
    print_table(title, report)


if __name__ == "__main__":
    main()
