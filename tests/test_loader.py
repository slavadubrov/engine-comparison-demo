"""The files that the loader leaves in .data/."""

import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from engine_comparison.data import loader

CONTENT = b"taxi" * 1000


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", str(len(CONTENT)))
        self.end_headers()
        # /half announces the full length and closes the connection after one half.
        self.wfile.write(CONTENT[:2000] if self.path == "/half" else CONTENT)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def test_download(server, tmp_path):
    """A download that stops halfway must not count as downloaded."""
    dest = tmp_path / "trips.parquet"
    with pytest.raises(ConnectionError, match="received 2,000 of 4,000 bytes"):
        loader._download(f"{server}/half", dest)
    assert not dest.exists()

    loader._download(f"{server}/all", dest)
    assert dest.read_bytes() == CONTENT
    assert list(tmp_path.iterdir()) == [dest]


def test_align_columns(tmp_path):
    """January 2023 has other column types than the other months of that year."""
    january = pa.table({"zone": pa.array([1, 2], "int64"), "airport_fee": [0.5, None]})
    february = pa.table({"zone": pa.array([3], "int32"), "Airport_fee": [1.5]})
    files = [tmp_path / "01.parquet", tmp_path / "02.parquet"]
    pq.write_table(january, files[0])
    pq.write_table(february, files[1])

    loader._align_columns(files)

    assert pq.read_schema(files[0]).equals(february.schema)
    assert pq.read_table(files[0]).to_pydict() == {
        "zone": [1, 2],
        "Airport_fee": [0.5, None],
    }
    assert sorted(tmp_path.iterdir()) == files

    pq.write_table(january.drop_columns("zone"), files[0])
    with pytest.raises(ValueError, match="other columns"):
        loader._align_columns(files)
