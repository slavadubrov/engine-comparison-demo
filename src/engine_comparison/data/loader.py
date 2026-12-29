"""Download the benchmark data once and keep it in .data/.

  - NYC Yellow Taxi trip records, one Parquet file for each month (661 MB for 2024)
    https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
  - The table of the 265 taxi zones (CSV)
  - Food-101 photos (28 MB for 500 photos)
    https://huggingface.co/datasets/ethz/food101

The benchmark scripts call these functions too. They download only what is missing.

Usage:
    uv run python -m engine_comparison.data.loader
"""

from __future__ import annotations

import atexit
import gc
import os
import time
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq
from rich.console import Console
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)

from engine_comparison.constants import (
    DEFAULT_N_IMAGES,
    DEFAULT_TAXI_YEAR,
    IMAGES_DIR,
    TAXI_DIR,
    TAXI_MONTHS,
    TAXI_TRIPS_URL,
    TAXI_ZONES_URL,
)

console = Console()

MB = 1024 * 1024
TIMEOUT_SECONDS = 60


# ---------------------------------------------------------------------------
# Taxi trips
# ---------------------------------------------------------------------------


def _download(url: str, dest: Path) -> None:
    """Download a file. It gets its name only when all bytes have arrived.

    A file under the final name counts as downloaded, so a part must not have it.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(f"{dest.name}.part")
    request = urllib.request.Request(
        url, headers={"User-Agent": "engine-comparison-demo/0.1"}
    )
    with (
        urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response,
        open(part, "wb") as file,
        Progress(
            TextColumn("{task.description}"),
            BarColumn(),
            DownloadColumn(),
            TransferSpeedColumn(),
            TimeRemainingColumn(),
        ) as progress,
    ):
        size = int(response.headers.get("Content-Length", 0))
        task = progress.add_task(dest.name, total=size or None)
        while chunk := response.read(64 * 1024):
            file.write(chunk)
            progress.advance(task, len(chunk))

    # A lost connection ends the loop without an error.
    received = part.stat().st_size
    if size and received != size:
        raise ConnectionError(
            f"{url}: received {received:,} of {size:,} bytes. Start the download again."
        )
    part.replace(dest)


def trips_pattern(year: int = DEFAULT_TAXI_YEAR) -> str:
    """The pattern that matches the trip files of one year."""
    return str(TAXI_DIR / f"yellow_tripdata_{year}-*.parquet")


def _align_columns(trip_files: list[Path]) -> None:
    """Rewrite each file that has other column types than the last month.

    January 2023 stores the zones as int64, the other months of that year as int32,
    and it writes airport_fee in lower case. Polars and DataFusion do not read such
    files together.
    """
    expected = pq.read_schema(trip_files[-1])
    for path in trip_files[:-1]:
        schema = pq.read_schema(path)
        if schema.equals(expected):
            continue
        if [n.lower() for n in schema.names] != [n.lower() for n in expected.names]:
            raise ValueError(
                f"{path.name} has other columns than {trip_files[-1].name}"
            )
        table = pq.read_table(path).rename_columns(expected.names).cast(expected)
        part = path.with_name(f"{path.name}.part")
        pq.write_table(table, part, compression="zstd")
        part.replace(path)


def load_nyc_taxi(year: int = DEFAULT_TAXI_YEAR) -> tuple[list[Path], Path]:
    """Return the trip files of the year and the zone table. Download what is missing."""
    trip_files = []
    for month in TAXI_MONTHS:
        path = TAXI_DIR / f"yellow_tripdata_{year}-{month:02d}.parquet"
        if not path.exists():
            _download(TAXI_TRIPS_URL.format(year=year, month=month), path)
        trip_files.append(path)
    _align_columns(trip_files)

    zones_path = TAXI_DIR / "taxi_zone_lookup.csv"
    if not zones_path.exists():
        _download(TAXI_ZONES_URL, zones_path)
    return trip_files, zones_path


def describe_trips(trip_files: list[Path]) -> dict:
    """Rows, columns and size. Reads only the metadata of the files."""
    metadata = [pq.read_metadata(path) for path in trip_files]
    return {
        "rows": sum(m.num_rows for m in metadata),
        "columns": metadata[0].num_columns,
        "size_mb": round(sum(path.stat().st_size for path in trip_files) / MB, 1),
    }


# ---------------------------------------------------------------------------
# Photos
# ---------------------------------------------------------------------------


def load_food101_images(n_images: int = DEFAULT_N_IMAGES) -> Path:
    """Return the folder with at least n_images photos. Download them if needed."""
    if len(list(IMAGES_DIR.glob("*.jpg"))) >= n_images:
        return IMAGES_DIR

    # Imported here because the taxi benchmark does not need it.
    # Its Hub client reads the two variables when it is imported.
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    from datasets import load_dataset

    # The stream leaves threads behind that can crash Python when it stops.
    atexit.register(gc.collect)

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    # Streaming reads only the photos that it needs, not the whole data set.
    photos = load_dataset(
        "ethz/food101",
        split="train",
        streaming=True,
        revision="83488de741c1bd1ce27aa6a2b33e19c7bdf92ca9",
    )
    with Progress(
        TextColumn("{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeRemainingColumn(),
    ) as progress:
        task = progress.add_task("Food-101 photos", total=n_images)
        for i, example in enumerate(photos.take(n_images)):
            path = IMAGES_DIR / f"food_{i:05d}.jpg"
            if not path.exists():
                example["image"].convert("RGB").save(path, "JPEG", quality=90)
            progress.advance(task)

    # Close the connections to the Hub, otherwise the script can hang at the end.
    del photos
    gc.collect()
    return IMAGES_DIR


def main() -> None:
    trip_files, zones_path = load_nyc_taxi()
    trips = describe_trips(trip_files)
    console.print(
        f"Taxi trips: {trips['rows']:,} rows, {trips['columns']} columns, "
        f"{trips['size_mb']} MB in {len(trip_files)} files"
    )
    console.print(f"Taxi zones: {len(zones_path.read_text().splitlines()) - 1} rows")

    photos = list(load_food101_images().glob("*.jpg"))
    size = sum(path.stat().st_size for path in photos) / MB
    console.print(f"Food-101:   {len(photos)} photos, {size:.0f} MB")

    time.sleep(0.1)  # let the threads of the photo stream stop


if __name__ == "__main__":
    main()
