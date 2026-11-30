"""The shared server answers on IPv4 and IPv6 from one port."""

from __future__ import annotations

import socket
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from potluck.httpkit import DualStackServer, send_json  # noqa: E402


class Hello(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        send_json(self, 200, {"ok": True})

    def log_message(self, *args) -> None:
        pass


def ipv6_loopback() -> bool:
    try:
        with socket.socket(socket.AF_INET6) as probe:
            probe.bind(("::1", 0))
        return True
    except OSError:
        return False


@pytest.fixture
def port():
    server = DualStackServer(("::", 0), Hello)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()
    server.server_close()


def get(url: str) -> int:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=5) as response:
        return response.status


def test_answers_over_ipv4(port):
    assert get(f"http://127.0.0.1:{port}/") == 200


@pytest.mark.skipif(not ipv6_loopback(), reason="this machine has no IPv6 loopback")
def test_answers_over_ipv6(port):
    assert get(f"http://[::1]:{port}/") == 200


def test_a_body_cut_short_is_refused():
    import io
    from types import SimpleNamespace

    from potluck.httpkit import HttpError, read_body

    whole = SimpleNamespace(headers={"Content-Length": "4"}, rfile=io.BytesIO(b"GGUF"))
    assert read_body(whole, 100) == b"GGUF"
    cut = SimpleNamespace(headers={"Content-Length": "9"}, rfile=io.BytesIO(b"GGUF"))
    with pytest.raises(HttpError) as refused:
        read_body(cut, 100)
    assert refused.value.status == 400
