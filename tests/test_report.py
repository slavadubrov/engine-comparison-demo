"""The result files: what is written, and which files may be compared."""

import json

import pytest

from engine_comparison.benchmarks import report
from engine_comparison.benchmarks.aggregate import load_reports


def test_result_file(tmp_path):
    path = tmp_path / "results.json"
    runs = {"Pandas": [3.0, 1.0, 2.0], "Daft": [0.9, 0.4, 0.5]}
    written = report.save_json(path, "tabular", {"rows": 6}, runs, {"Pandas": "3.0.0"})

    assert json.loads(path.read_text()) == written
    assert written["run_seconds"] == runs
    assert report.medians(written) == {"Pandas": 2.0, "Daft": 0.5}

    report.print_table("Taxi query", written)
    report.save_chart("Taxi query", tmp_path / "chart.png", written)
    assert (tmp_path / "chart.png").stat().st_size > 1000


def test_files_from_different_data(tmp_path):
    python, rust = tmp_path / "python.json", tmp_path / "rust.json"
    python.write_text(json.dumps({"dataset": {"images": 100}}))
    assert len(load_reports([python, rust], "images")) == 1

    rust.write_text(json.dumps({"dataset": {"images": 500}}))
    with pytest.raises(SystemExit, match="different data"):
        load_reports([python, rust], "images")
