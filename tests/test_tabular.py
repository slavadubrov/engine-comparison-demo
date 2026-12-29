"""All four engines on six trips, a table that is small enough to check by hand."""

import os

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datafusion import SessionContext

from engine_comparison.benchmarks import tabular


@pytest.fixture
def files(tmp_path):
    trips = pa.table(
        {
            "PULocationID": pa.array([1, 1, 2, 2, 3, 9], pa.int32()),
            "fare_amount": [10.0, 12.5, 30.0, 50.0, 8.0, 99.0],
            "total_amount": [14.0, 16.0, 36.0, 60.0, 11.0, 120.0],
            "tip_amount": [1.0, 2.0, 0.0, 5.0, 0.0, 10.0],
        }
    )
    pq.write_table(trips, tmp_path / "trips-01.parquet")
    zones = tmp_path / "zones.csv"
    zones.write_text(
        "LocationID,Borough,Zone,service_zone\n"
        "1,Queens,JFK Airport,Airports\n"
        "2,N/A,Outside of NYC,N/A\n"
        "3,Bronx,Co-Op City,Boro Zone\n"
    )
    return str(tmp_path / "trips-*.parquet"), str(zones)


@pytest.mark.parametrize("engine", tabular.ENGINES)
def test_engine(engine, files):
    # A fare of exactly 10 is dropped, zone 9 is not in the CSV, "N/A" stays text.
    seconds, table = tabular.ENGINES[engine](*files, n_runs=2)
    assert tabular.result_rows(table) == [
        ("N/A", "Outside of NYC", 96.0, 2, 2.5),
        ("Queens", "JFK Airport", 16.0, 1, 2.0),
    ]
    assert len(seconds) == 2


def test_other_rows_stop_the_run():
    row = {"Borough": "Queens", "Zone": "JFK Airport", "trips": 1, "avg_tip": 2.0}
    right = pa.Table.from_pylist([row | {"revenue": 16.0}])
    wrong = pa.Table.from_pylist([row | {"revenue": 16.01}])
    tabular.check_results({"Pandas": right, "Polars": right})
    with pytest.raises(SystemExit, match="Daft returned other rows"):
        tabular.check_results({"Pandas": right, "Daft": wrong})


def limits():
    """The number of threads that Polars, DataFusion and PyArrow use in this process."""
    config = tabular.datafusion_config
    config = config.set("datafusion.catalog.information_schema", "true")
    show = SessionContext(config).sql("SHOW datafusion.execution.target_partitions")
    partitions = int(show.to_pydict()["value"][0])
    return pl.thread_pool_size(), partitions, pa.cpu_count()


def test_thread_limit():
    assert tabular.with_threads(2, limits) == (2, 2, 2)
    # Daft in the new process must not get the memory settings of Polars.
    assert "_RJEM_MALLOC_CONF" not in os.environ


def test_other_rows_stop_a_limited_run(files):
    # Pandas reads the empty zone name as "", the other engines read it as null.
    trips, zones = files
    with open(zones, "a") as file:
        file.write("9,Queens,,N/A\n")
    with pytest.raises(SystemExit, match="Polars returned other rows"):
        tabular.with_threads(2, tabular.time_engines, trips, zones, 1)
