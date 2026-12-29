"""A download that stops halfway must not count as downloaded."""

import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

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
    dest = tmp_path / "trips.parquet"
    with pytest.raises(ConnectionError, match="received 2,000 of 4,000 bytes"):
        loader._download(f"{server}/half", dest)
    assert not dest.exists()

    loader._download(f"{server}/all", dest)
    assert dest.read_bytes() == CONTENT
    assert list(tmp_path.iterdir()) == [dest]
