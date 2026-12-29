"""Time one image job on Food-101 photos in Pandas with Pillow and in Daft.

Both do the same work: read each JPEG file, decode it to RGB, resize it to 224×224
(bilinear). Pandas calls Pillow for one photo after the other. Daft has its own
image functions and runs them in parallel. The script reports the median of --runs
runs and stops with an error when an engine does not return one image per file.

Polars and DataFusion have no image functions, so they are not part of this job.

Usage:
    uv run python -m engine_comparison.benchmarks.multimodal
    uv run python -m engine_comparison.benchmarks.multimodal --images 1000 --runs 5
"""

from __future__ import annotations

import argparse
import platform
from importlib.metadata import version

import daft
import numpy as np
import pandas as pd
from daft import col
from PIL import Image

from engine_comparison.benchmarks.report import (
    console,
    print_runs,
    print_table,
    save_chart,
    save_json,
)
from engine_comparison.benchmarks.tabular import timeit
from engine_comparison.constants import (
    DEFAULT_BENCHMARK_RUNS,
    DEFAULT_N_IMAGES,
    MULTIMODAL_CHART_OUTPUT,
    MULTIMODAL_JSON_OUTPUT,
    TARGET_IMAGE_SIZE,
)
from engine_comparison.data.loader import load_food101_images

# ---------------------------------------------------------------------------
# The timed job
# ---------------------------------------------------------------------------


def bench_pandas_pillow(paths: list[str], n_runs: int) -> tuple[list[float], list]:
    """Return the seconds of every run and the shape of every resized image."""

    def job():
        df = pd.DataFrame({"path": paths})
        df["image"] = df["path"].apply(lambda p: Image.open(p).convert("RGB"))
        df["resized"] = df["image"].apply(
            lambda img: img.resize(TARGET_IMAGE_SIZE, Image.BILINEAR)
        )
        return df["resized"].tolist()

    seconds, images = timeit(job, n_runs)
    return seconds, [np.asarray(img).shape for img in images]


def bench_daft_native(paths: list[str], n_runs: int) -> tuple[list[float], list]:
    """Return the seconds of every run and the shape of every resized image."""

    def job():
        return (
            daft.from_pydict({"path": paths})
            .with_column("image", col("path").download().decode_image(mode="RGB"))
            .with_column("resized", col("image").resize(*TARGET_IMAGE_SIZE))
            .select("resized")
            .collect()
        )

    seconds, df = timeit(job, n_runs)
    return seconds, [np.asarray(img).shape for img in df.to_pydict()["resized"]]


ENGINES = {"Pandas + Pillow": bench_pandas_pillow, "Daft": bench_daft_native}
VERSIONS = {
    "Pandas + Pillow": f"{version('pandas')} + {version('pillow')}",
    "Daft": version("daft"),
    "Python": platform.python_version(),
}


# ---------------------------------------------------------------------------
# Run and check
# ---------------------------------------------------------------------------


def check_outputs(engine: str, shapes: list, n: int) -> None:
    """Stop if the engine did not return n RGB images of the target size."""
    w, h = TARGET_IMAGE_SIZE
    if shapes != [(h, w, 3)] * n:
        raise SystemExit(f"{engine} did not return {n} RGB images of {w}×{h} pixels.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Time one image job in Pandas with Pillow and in Daft."
    )
    parser.add_argument(
        "--images",
        type=int,
        default=DEFAULT_N_IMAGES,
        help="number of Food-101 photos (default: %(default)s)",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=DEFAULT_BENCHMARK_RUNS,
        help="runs of each engine, the median counts (default: %(default)s)",
    )
    args = parser.parse_args()

    images_dir = load_food101_images(args.images)
    paths = [str(p) for p in sorted(images_dir.glob("*.jpg"))[: args.images]]
    title = f"Image job, {len(paths)} photos, median of {args.runs} runs"
    console.print(f"\n{title}")

    seconds = {}
    for engine, bench in ENGINES.items():
        seconds[engine], shapes = bench(paths, args.runs)
        check_outputs(engine, shapes, len(paths))
        print_runs(engine, seconds[engine])

    dataset = {
        "name": "Food-101",
        "images": len(paths),
        "target_size": list(TARGET_IMAGE_SIZE),
        "runs": args.runs,
    }
    report = save_json(MULTIMODAL_JSON_OUTPUT, "multimodal", dataset, seconds, VERSIONS)
    save_chart(title, MULTIMODAL_CHART_OUTPUT, report)
    print_table(title, report)


if __name__ == "__main__":
    main()
