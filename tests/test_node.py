"""Node agent loop with a stand-in baker: no model needed."""

from __future__ import annotations

import json
import os
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from potluck.node import (  # noqa: E402
    MAX_LINE_TOKENS,
    MAX_NOTE_LINES,
    Bake,
    NodeAgent,
    NodeState,
    chunk_id,
    d2l_baker,
    drop_old_chunks,
    http_publisher,
    make_handler,
    note_lines,
    note_sha,
)


def fake_bake(text: str) -> Bake:
    lines = note_lines(text)
    if any("too long" in line for line in lines):
        raise ValueError(f"line 1 is 90 tokens; the limit is {MAX_LINE_TOKENS}. Split it into two lines.")
    return Bake([chunk_id(line) for line in lines], len(lines), 1.25, 0.01, 10 * len(lines))


def test_bakes_once_per_note_text_and_counts_versions(tmp_path):
    note = tmp_path / "note.txt"
    agent = NodeAgent(note, fake_bake)
    assert agent.step() is None  # no note yet
    note.write_text("Sam lands at 6:40 pm.\nSam does not eat pork.")
    first = agent.step()
    assert first.version == 1 and first.chunks == [chunk_id("Sam lands at 6:40 pm."), chunk_id("Sam does not eat pork.")]
    assert agent.step() is None  # unchanged
    note.write_text("  Sam lands at 6:40 pm.  \n\n\nSam does not eat pork.\n")
    assert agent.step() is None  # blank lines and spaces only
    note.write_text("Sam lands at 9:15 pm.\nSam does not eat pork.")
    second = agent.step()
    assert second.version == 2 and second.chunks[1] == first.chunks[1] and second.chunks[0] != first.chunks[0]
    assert NodeAgent(note, fake_bake).step().version == 3  # version survives a restart


def test_published_payload_never_contains_the_note_text(tmp_path):
    note = tmp_path / "note.txt"
    note.write_text("Uncle Walt is diabetic.")
    sent = []
    agent = NodeAgent(note, fake_bake, lambda baked: sent.append(baked) or 0.2)
    baked = agent.step()
    assert baked.published and baked.publish_seconds == 0.2
    public = sent[0].public()
    assert "Walt" not in json.dumps(public) and "diabetic" not in json.dumps(public)
    assert public["note_sha"] == note_sha("Uncle Walt is diabetic.")[:12] and public["lines"] == 1


def test_failed_publish_is_retried_later(tmp_path):
    note = tmp_path / "note.txt"
    note.write_text("fact")
    now = [100.0]
    attempts = []

    def publish(baked):
        attempts.append(now[0])
        if len(attempts) == 1:
            raise OSError("hub unreachable")
        return 0.1

    agent = NodeAgent(note, fake_bake, publish, clock=lambda: now[0])
    baked = agent.step()
    assert not baked.published and "unreachable" in baked.publish_error
    agent.step()
    assert len(attempts) == 1  # too soon
    now[0] += 5
    agent.step()
    assert baked.published and baked.publish_error is None


def test_bad_note_reports_an_error_and_is_not_baked_again(tmp_path):
    note = tmp_path / "note.txt"
    note.write_text("this is too long")
    calls = []

    def bake(text):
        calls.append(text)
        return fake_bake(text)

    agent = NodeAgent(note, bake)
    assert agent.step() is None and "limit is" in agent.last_error
    agent.step()
    assert len(calls) == 1
    assert agent.wait_for(note_sha("this is too long"), timeout=0.1) is None
    note.write_text("short fact")
    assert agent.step().version == 1 and agent.last_error is None


class FakeRuntime:
    """Counts bakes and returns a tiny adapter with the real tensor layout."""

    scaling = 2.0
    layer_indices = [0, 1]

    def __init__(self) -> None:
        self.baked: list[str] = []

    def _ctx_ids(self, line: str):
        return type("Ids", (), {"shape": (1, 10 + len(line.split()))})()

    def bake(self, line: str):
        np = pytest.importorskip("numpy")
        self.baked.append(line)
        tensor = lambda *shape: type("T", (), {"numpy": lambda self: np.ones(shape, dtype=np.float32)})()  # noqa: E731
        return type("Adapter", (), {"weights": {"down_proj": {"A": tensor(2, 8, 12), "B": tensor(2, 8, 6)}}})()


def test_baker_bakes_only_new_lines_and_enforces_the_limits(tmp_path):
    pytest.importorskip("gguf")
    runtime = FakeRuntime()
    bake = d2l_baker(runtime, tmp_path / "chunks")
    first = bake("Sam lands at 6:40 pm.\nSam does not eat pork.")
    assert first.new_chunks == 2 and len(runtime.baked) == 2
    for chunk in first.chunks:
        assert (tmp_path / "chunks" / f"{chunk}.gguf").read_bytes()[:4] == b"GGUF"
    second = bake("Sam lands at 9:15 pm.\nSam does not eat pork.")
    assert second.new_chunks == 1 and runtime.baked[-1] == "Sam lands at 9:15 pm."
    assert bake("Sam lands at 6:40 pm.\nSam does not eat pork.").new_chunks == 0  # the old line was kept on disk
    with pytest.raises(ValueError, match=f"limit is {MAX_NOTE_LINES}"):
        bake("\n".join(f"fact {i}" for i in range(MAX_NOTE_LINES + 1)))
    with pytest.raises(ValueError, match="Split it into two lines"):
        bake("word " * MAX_LINE_TOKENS)
    assert len(runtime.baked) == 3  # a rejected note bakes nothing


def test_old_chunk_files_are_dropped_but_never_one_in_use(tmp_path):
    for age, name in enumerate(["used", "new", "old", "older"]):
        path = tmp_path / f"{name}.gguf"
        path.write_bytes(b"GGUF")
        os.utime(path, (1000 - age, 1000 - age))
    os.utime(tmp_path / "used.gguf", (1, 1))
    (tmp_path / "_bias.gguf").write_bytes(b"GGUF")
    drop_old_chunks(tmp_path, {"used"}, limit=2)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["_bias.gguf", "new.gguf", "used.gguf"]


def test_publisher_sends_ids_then_only_the_chunk_files_the_hub_lacks(tmp_path):
    lines = ["Sam lands at 6:40 pm.", "Sam does not eat pork."]
    have, lack = chunk_id(lines[0]), chunk_id(lines[1])
    (tmp_path / f"{have}.gguf").write_bytes(b"GGUFhave")
    (tmp_path / f"{lack}.gguf").write_bytes(b"GGUFlack")
    seen = []

    class Hub(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_PUT(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            seen.append((self.path, self.headers.get("X-Potluck-Key"), body))
            listings = sum(1 for path, _, _ in seen if path.endswith("/adapter"))
            reply = {"missing": [lack]} if self.path.endswith("/adapter") and listings == 1 else {"missing": []}
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Hub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        note = tmp_path / "note.txt"
        note.write_text("\n".join(lines))
        publish = http_publisher(f"http://127.0.0.1:{server.server_address[1]}", "s3cret", "sam", tmp_path)
        baked = NodeAgent(note, fake_bake, publish).step()
    finally:
        server.shutdown()
    assert baked.published
    assert [path for path, _, _ in seen] == ["/api/nodes/sam/adapter", f"/api/chunks/{lack}", "/api/nodes/sam/adapter"]
    assert all(key == "s3cret" for _, key, _ in seen)
    assert json.loads(seen[0][2])["chunks"] == [have, lack] and seen[1][2] == b"GGUFlack"
    assert not any(b"pork" in body or b"6:40" in body for _, _, body in seen)


def _http(url: str, method: str = "GET", body: dict | None = None, key: str | None = None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, method=method, headers={"X-Potluck-Key": key} if key else {})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def test_http_note_edit_bakes_and_reports_timings(tmp_path):
    state = NodeState("sam", "s3cret", tmp_path / "note.txt")
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        status, body = _http(f"{base}/health")
        assert status == 200 and json.loads(body)["ready"] is False
        assert _http(f"{base}/note", key="s3cret")[0] == 503  # still loading

        # Routing needs only the note file, so it works before the model is loaded.
        (tmp_path / "note.txt").write_text("Sam lands at 6:40 pm.\nPriya cannot eat gluten.")
        assert _http(f"{base}/route", "POST", {"question": "What can Priya not eat?"})[0] == 401
        status, body = _http(f"{base}/route", "POST", {"question": "What can Priya not eat?"}, "s3cret")
        assert status == 200 and json.loads(body) == {"chunks": [chunk_id("Priya cannot eat gluten.")], "lines": 2}
        assert b"gluten" not in body
        assert _http(f"{base}/route", "POST", {"question": "  "}, "s3cret")[0] == 400

        agent = NodeAgent(tmp_path / "note.txt", fake_bake, poll_seconds=0.01)
        state.agent = agent
        threading.Thread(target=agent.run_forever, daemon=True).start()

        assert _http(f"{base}/note")[0] == 401
        assert _http(f"{base}/note", "PUT", {"text": "Sam lands at 6:40 pm."})[0] == 401
        status, body = _http(f"{base}/note", "PUT", {"text": "Sam lands at 6:40 pm.\nSam does not eat pork."}, "s3cret")
        result = json.loads(body)
        assert status == 200 and result["version"] == 2 and result["lines"] == 2 and result["bake_seconds"] == 1.25
        assert json.loads(_http(f"{base}/note", key="s3cret")[1])["text"].startswith("Sam lands at 6:40 pm.")
        assert _http(f"{base}/adapter.gguf", key="s3cret")[0] == 404  # adapters leave only through the hub
        assert _http(f"{base}/note", "PUT", {"text": "   "}, "s3cret")[0] == 400
        status, body = _http(f"{base}/note", "PUT", {"text": "this is too long"}, "s3cret")
        assert status == 422 and "limit is" in json.loads(body)["error"]
    finally:
        server.shutdown()
