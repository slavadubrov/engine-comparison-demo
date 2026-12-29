"""Settings of the benchmarks: data, number of runs, output files."""

from pathlib import Path

DEFAULT_BENCHMARK_RUNS = 3
"""Runs of each engine. The median counts."""

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

DATA_DIR = Path(".data")
"""Downloaded files. Git ignores this folder."""

TAXI_DIR = DATA_DIR / "nyc_taxi"
IMAGES_DIR = DATA_DIR / "food101"

DEFAULT_TAXI_YEAR = 2024

TAXI_MONTHS = list(range(1, 13))

TAXI_TRIPS_URL = (
    "https://d37ci6vzurychx.cloudfront.net/trip-data/"
    "yellow_tripdata_{year}-{month:02d}.parquet"
)

TAXI_ZONES_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"

DEFAULT_N_IMAGES = 500

TARGET_IMAGE_SIZE = (224, 224)
"""Input size of common image models, for example ResNet and ViT."""

# ---------------------------------------------------------------------------
# Output files
# ---------------------------------------------------------------------------

BENCHMARKS_OUTPUT_DIR = Path("benchmarks")

# Written by the Python benchmarks.
TABULAR_JSON_OUTPUT = BENCHMARKS_OUTPUT_DIR / "tabular_results.json"
MULTIMODAL_JSON_OUTPUT = BENCHMARKS_OUTPUT_DIR / "multimodal_results.json"
THREADS_JSON_OUTPUT = BENCHMARKS_OUTPUT_DIR / "thread_results.json"

# Written by the Rust program.
RUST_TABULAR_JSON_OUTPUT = BENCHMARKS_OUTPUT_DIR / "rust_tabular_results.json"
RUST_MULTIMODAL_JSON_OUTPUT = BENCHMARKS_OUTPUT_DIR / "rust_multimodal_results.json"

# Charts of one benchmark, and of Python and Rust together. Git ignores them.
TABULAR_CHART_OUTPUT = BENCHMARKS_OUTPUT_DIR / "benchmark_results.png"
MULTIMODAL_CHART_OUTPUT = BENCHMARKS_OUTPUT_DIR / "multimodal_results.png"
COMBINED_TABULAR_CHART = BENCHMARKS_OUTPUT_DIR / "combined_tabular.png"
COMBINED_MULTIMODAL_CHART = BENCHMARKS_OUTPUT_DIR / "combined_multimodal.png"
