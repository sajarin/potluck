"""Small HTTP helpers shared by the node and hub services (standard library only).

Both services are reachable from other machines (a Sprite URL, a port
forward, the Fly private network), so every endpoint that returns or changes
anything requires the deployment key, bodies are size limited, and error
responses never include paths or stack traces.
"""

from __future__ import annotations

import hmac
import json
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

KEY_HEADER = "X-Potluck-Key"
CORS_HEADERS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Headers": f"{KEY_HEADER}, Content-Type",
    "Access-Control-Allow-Methods": "GET, PUT, POST, OPTIONS",
    "Access-Control-Max-Age": "600",
}


class DualStackServer(ThreadingHTTPServer):
    """Threaded HTTP server that accepts IPv4 and IPv6 on one port.

    Sprite URLs and port forwards arrive over IPv4. The Fly private network
    (6PN), which nodes use to reach the hub, is IPv6 only. Bind it to ``"::"``.
    """

    address_family = socket.AF_INET6

    def server_bind(self) -> None:
        self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        super().server_bind()


class HttpError(Exception):
    """An error that is safe to show to the caller."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def key_ok(handler: BaseHTTPRequestHandler, key: str) -> bool:
    supplied = handler.headers.get(KEY_HEADER, "")
    return bool(key) and hmac.compare_digest(supplied.encode(), key.encode())


def require_key(handler: BaseHTTPRequestHandler, key: str) -> None:
    if not key_ok(handler, key):
        raise HttpError(401, "missing or wrong key")


def read_body(handler: BaseHTTPRequestHandler, limit: int) -> bytes:
    try:
        length = int(handler.headers.get("Content-Length", ""))
    except ValueError:
        raise HttpError(411, "Content-Length required") from None
    if length < 0 or length > limit:
        raise HttpError(413, f"body larger than {limit} bytes")
    body = handler.rfile.read(length)
    if len(body) != length:  # the sender gave up part-way; half an adapter must never be stored
        raise HttpError(400, "body shorter than its Content-Length")
    return body


def read_json(handler: BaseHTTPRequestHandler, limit: int = 64_000) -> dict:
    try:
        payload = json.loads(read_body(handler, limit) or b"{}")
    except (ValueError, UnicodeDecodeError):
        raise HttpError(400, "body is not valid JSON") from None
    if not isinstance(payload, dict):
        raise HttpError(400, "body must be a JSON object")
    return payload


def send(
    handler: BaseHTTPRequestHandler,
    status: int,
    body: bytes,
    content_type: str,
    *,
    cors: bool = False,
) -> None:
    handler.send_response(status)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    if cors:
        for name, value in CORS_HEADERS.items():
            handler.send_header(name, value)
    handler.end_headers()
    handler.wfile.write(body)


def send_json(handler: BaseHTTPRequestHandler, status: int, payload, *, cors: bool = False) -> None:
    send(handler, status, json.dumps(payload, ensure_ascii=False).encode(), "application/json", cors=cors)
