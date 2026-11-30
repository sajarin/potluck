"""Potluck node: one Sprite, one household's private note, one adapter per note line.

The agent loop is the whole node: watch the note, and when its text changes,
bake the lines that are new and publish the result. Each line of the note is
baked on its own into a small adapter file (a "chunk"), so a bake never needs
more memory than one sentence does, and changing one line costs one bake and
one upload. The note text never leaves this machine through the hub: the hub
receives chunk files, their ids, a version number, timings and a hash of the
note.

The node also answers one question about its note without revealing it: which
lines a question is about (``POST /route``, see ``potluck/route.py``). The hub
then answers with only those lines' adapters.

Run as a Sprite service:

    python -m potluck.node --name maya --note ~/potluck-data/note.txt \
        --d2l-repo ~/doc-to-lora --checkpoint <pytorch_model.bin> --base-model <dir>

The deployment key is read from the POTLUCK_KEY environment variable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler
from pathlib import Path

from potluck.httpkit import CORS_HEADERS, KEY_HEADER, DualStackServer, HttpError, read_json, require_key, send_json
from potluck.route import route

MAX_NOTE_CHARS = 2000
MAX_NOTE_LINES = 8  # the gemma_2b_d2l checkpoint was trained on up to 8 chunks combined
# One line is one bake. Lines of up to 42 tokens were baked on an 8 GB Sprite;
# a single 140-token bake ran the Sprite out of memory and it restarted.
MAX_LINE_TOKENS = 44
KEPT_CHUNKS = 24  # chunk files kept on disk, so a line that comes back is not baked again
RETRY_PUBLISH_SECONDS = 2.0
UPLOAD_TIMEOUT_SECONDS = 300  # one 9.6 MB file; the private network can be slow
BIAS_FILE = "_bias.gguf"


def note_lines(text: str) -> list[str]:
    """The note as the lines that get baked: stripped, blank lines dropped."""
    return [line.strip() for line in text.splitlines() if line.strip()]


def note_sha(text: str) -> str:
    return hashlib.sha256("\n".join(note_lines(text)).encode()).hexdigest()


def chunk_id(line: str) -> str:
    """Name of the adapter file baked from one note line."""
    return hashlib.sha256(line.encode()).hexdigest()[:16]


@dataclass
class Bake:
    """What baking a note produced: its chunk ids in line order, and the cost."""

    chunks: list[str]
    new_chunks: int
    bake_seconds: float
    convert_seconds: float
    nbytes: int


@dataclass
class Baked:
    """One version of the note's adapters and what the node is willing to say about it."""

    version: int
    note_sha: str
    chunks: list[str]
    new_chunks: int
    nbytes: int
    bake_seconds: float
    convert_seconds: float
    baked_at: float
    published: bool = False
    publish_seconds: float | None = None
    publish_error: str | None = None

    def public(self) -> dict:
        return {
            "version": self.version,
            "note_sha": self.note_sha[:12],
            "lines": len(self.chunks),
            "new_lines": self.new_chunks,
            "adapter_mb": round(self.nbytes / 1e6, 2),
            "bake_seconds": self.bake_seconds,
            "convert_seconds": self.convert_seconds,
            "baked_at": self.baked_at,
            "published": self.published,
            "publish_seconds": self.publish_seconds,
            "publish_error": self.publish_error,
        }


# (note text) -> chunk ids and cost; chunk files are on disk when it returns
BakeFn = Callable[[str], Bake]
# (baked adapter) -> seconds the publish took; raises on failure
PublishFn = Callable[[Baked], float]


class NodeAgent:
    """Observe the note, bake when it changed, publish what was baked."""

    def __init__(
        self,
        note_path: str | Path,
        bake: BakeFn,
        publish: PublishFn | None = None,
        *,
        poll_seconds: float = 0.2,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.note_path = Path(note_path)
        self._bake = bake
        self._publish = publish
        self.poll_seconds = poll_seconds
        self._clock = clock
        self.current: Baked | None = None
        self.last_error: str | None = None
        self._failed_sha: str | None = None
        self._next_publish_try = 0.0
        self._changed = threading.Condition()
        self._version_path = self.note_path.with_name(self.note_path.name + ".version")
        self._version = self._load_version()

    def _load_version(self) -> int:
        try:
            return int(self._version_path.read_text().strip())
        except (OSError, ValueError):
            return 0

    def read_note(self) -> str:
        try:
            return self.note_path.read_text(encoding="utf-8")
        except OSError:
            return ""

    def write_note(self, text: str) -> str:
        """Replace the note atomically and return its hash."""
        self.note_path.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(dir=self.note_path.parent, prefix=".note-")
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            out.write(text)
        os.replace(temporary, self.note_path)
        return note_sha(text)

    def step(self) -> Baked | None:
        """One observe-decide-act cycle. Returns the adapter if one was baked."""
        text = self.read_note()
        sha = note_sha(text)
        current = self.current
        if not text.strip() or sha == self._failed_sha or (current and current.note_sha == sha):
            self._retry_publish()
            return None
        try:
            result = self._bake(text)
        except Exception as error:  # a bad note must not stop the loop
            self.last_error = str(error)
            self._failed_sha = sha
            with self._changed:
                self._changed.notify_all()
            return None
        self.last_error = None
        self._failed_sha = None
        self._version += 1
        try:
            self._version_path.write_text(str(self._version))
        except OSError:
            pass
        baked = Baked(
            self._version,
            sha,
            result.chunks,
            result.new_chunks,
            result.nbytes,
            result.bake_seconds,
            result.convert_seconds,
            self._clock(),
        )
        self._try_publish(baked)
        with self._changed:
            self.current = baked
            self._changed.notify_all()
        return baked

    def _try_publish(self, baked: Baked) -> None:
        if self._publish is None:
            return
        try:
            baked.publish_seconds = round(self._publish(baked), 3)
            baked.published = True
            baked.publish_error = None
        except Exception as error:
            baked.publish_error = str(error)
            self._next_publish_try = self._clock() + RETRY_PUBLISH_SECONDS

    def _retry_publish(self) -> None:
        current = self.current
        if current is None or current.published or self._publish is None:
            return
        if self._clock() >= self._next_publish_try:
            self._try_publish(current)
            with self._changed:
                self._changed.notify_all()

    def wait_for(self, sha: str, timeout: float) -> Baked | None:
        """Block until the note with this hash is baked (or failed to bake)."""
        deadline = time.monotonic() + timeout
        with self._changed:
            while True:
                if self.current is not None and self.current.note_sha == sha:
                    return self.current
                if self._failed_sha == sha:
                    return None
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._changed.wait(remaining)

    def run_forever(self) -> None:
        while True:
            self.step()
            time.sleep(self.poll_seconds)


def http_publisher(hub_url: str, key: str, node: str, chunk_dir: str | Path, node_url: str | None = None) -> PublishFn:
    """Publish by sending the hub the chunk ids, then the chunk files it lacks. The note is not sent."""
    base = hub_url.rstrip("/")
    chunk_dir = Path(chunk_dir)

    def put(path: str, data: bytes, content_type: str) -> dict:
        request = urllib.request.Request(
            base + path, data=data, headers={KEY_HEADER: key, "Content-Type": content_type}, method="PUT"
        )
        with urllib.request.urlopen(request, timeout=UPLOAD_TIMEOUT_SECONDS) as response:
            return json.loads(response.read() or b"{}")

    def publish(baked: Baked) -> float:
        listing = json.dumps(
            {
                "version": baked.version,
                "note_sha": baked.note_sha[:12],
                "bake_seconds": baked.bake_seconds,
                "chunks": baked.chunks,
                "url": node_url or "",
            }
        ).encode()
        started = time.perf_counter()
        reply = put(f"/api/nodes/{node}/adapter", listing, "application/json")
        missing = reply.get("missing") or []
        if missing:
            for chunk in missing:
                if chunk not in baked.chunks:  # the hub may only ask for what was offered
                    raise RuntimeError("the hub asked for a chunk this note does not have")
                put(f"/api/chunks/{chunk}", (chunk_dir / f"{chunk}.gguf").read_bytes(), "application/octet-stream")
            if put(f"/api/nodes/{node}/adapter", listing, "application/json").get("missing"):
                raise RuntimeError("the hub still lacks chunk files")
        return time.perf_counter() - started

    return publish


def publish_bias(hub_url: str, key: str, gguf: bytes) -> None:
    request = urllib.request.Request(
        f"{hub_url.rstrip('/')}/api/bias",
        data=gguf,
        headers={KEY_HEADER: key, "Content-Type": "application/octet-stream"},
        method="PUT",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        response.read()


class NodeState:
    """What the HTTP handler needs: the agent once it exists, and load progress."""

    def __init__(self, name: str, key: str, note_path: str | Path | None = None) -> None:
        self.name = name
        self.key = key
        self.note_path = Path(note_path) if note_path else None
        self.stage = "starting"
        self.agent: NodeAgent | None = None
        self.load_seconds: dict[str, float] = {}

    def summary(self) -> dict:
        agent = self.agent
        return {
            "node": self.name,
            "ready": agent is not None,
            "stage": self.stage,
            "load_seconds": self.load_seconds,
            "adapter": agent.current.public() if agent and agent.current else None,
            "error": agent.last_error if agent else None,
        }


def make_handler(state: NodeState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "potluck-node"

        def log_message(self, *args) -> None:  # request lines are not useful service logs
            pass

        def _route(self, method: str) -> None:
            try:
                self._dispatch(method)
            except HttpError as error:
                send_json(self, error.status, {"error": error.message}, cors=True)
            except Exception:
                send_json(self, 500, {"error": "internal error"}, cors=True)

        def _agent(self) -> NodeAgent:
            if state.agent is None:
                raise HttpError(503, f"node is still loading ({state.stage})")
            return state.agent

        def _dispatch(self, method: str) -> None:
            path = self.path.split("?", 1)[0]
            if method == "GET" and path == "/health":
                send_json(self, 200, {"ok": True, "node": state.name, "ready": state.agent is not None, "stage": state.stage}, cors=True)
                return
            require_key(self, state.key)
            if method == "GET" and path == "/state":
                send_json(self, 200, state.summary(), cors=True)
            elif method == "GET" and path == "/note":
                send_json(self, 200, {"text": self._agent().read_note()}, cors=True)
            elif method == "PUT" and path == "/note":
                self._put_note()
            elif method == "POST" and path == "/route":
                self._route_question()
            else:
                raise HttpError(404, "not found")

        def _route_question(self) -> None:
            """Which of this note's lines a question is about, as chunk ids. Needs no model, so it works while loading."""
            question = read_json(self).get("question")
            if not isinstance(question, str) or not question.strip() or len(question) > 400:
                raise HttpError(400, "question must be a short non-empty string")
            try:
                lines = note_lines(state.note_path.read_text(encoding="utf-8")) if state.note_path else []
            except OSError:
                lines = []
            chosen = route(question, lines)
            send_json(self, 200, {"chunks": [chunk_id(lines[i]) for i in chosen], "lines": len(lines)}, cors=True)

        def _put_note(self) -> None:
            agent = self._agent()
            text = read_json(self).get("text")
            if not isinstance(text, str) or not text.strip():
                raise HttpError(400, "text must be a non-empty string")
            if len(text) > MAX_NOTE_CHARS:
                raise HttpError(413, f"note longer than {MAX_NOTE_CHARS} characters")
            started = time.perf_counter()
            sha = agent.write_note(text)
            baked = agent.wait_for(sha, timeout=120)
            if baked is None:
                raise HttpError(422, agent.last_error or "note was not baked in time")
            send_json(self, 200, {**baked.public(), "total_seconds": round(time.perf_counter() - started, 3)}, cors=True)

        def do_GET(self) -> None:
            self._route("GET")

        def do_PUT(self) -> None:
            self._route("PUT")

        def do_POST(self) -> None:
            self._route("POST")

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            for name, value in CORS_HEADERS.items():
                self.send_header(name, value)
            self.send_header("Content-Length", "0")
            self.end_headers()

    return Handler


def d2l_baker(runtime, chunk_dir: str | Path) -> BakeFn:
    """Bake with the resident D2L runtime: one GGUF adapter file per note line in ``chunk_dir``."""
    from potluck.gguf_lora import write_gguf_lora

    chunk_dir = Path(chunk_dir)
    chunk_dir.mkdir(parents=True, exist_ok=True)

    def write(weights, path: Path) -> None:
        temporary = path.with_suffix(".part")
        write_gguf_lora(
            temporary,
            {m: {k: t.numpy() for k, t in ab.items()} for m, ab in weights.items()},
            scaling=runtime.scaling,
            layer_indices=runtime.layer_indices,
        )
        # A Sprite that restarts loses writes that were not synced; the hub must never be told about such a file.
        with open(temporary, "rb") as written:
            os.fsync(written.fileno())
        os.replace(temporary, path)

    def bake(text: str) -> Bake:
        lines = note_lines(text)
        if not lines:
            raise ValueError("note is empty")
        if len(lines) > MAX_NOTE_LINES:
            raise ValueError(f"note has {len(lines)} lines; the limit is {MAX_NOTE_LINES}")
        for number, line in enumerate(lines, 1):
            tokens = int(runtime._ctx_ids(line).shape[1])
            if tokens > MAX_LINE_TOKENS:
                raise ValueError(f"line {number} is {tokens} tokens; the limit is {MAX_LINE_TOKENS}. Split it into two lines.")
        chunks, new, bake_seconds, convert_seconds = [], 0, 0.0, 0.0
        for line in lines:
            chunk = chunk_id(line)
            path = chunk_dir / f"{chunk}.gguf"
            if path.is_file():
                os.utime(path)  # recently used chunks are the ones kept
            else:
                started = time.perf_counter()
                adapter = runtime.bake(line)
                baked = time.perf_counter()
                write(adapter.weights, path)
                bake_seconds += baked - started
                convert_seconds += time.perf_counter() - baked
                new += 1
            chunks.append(chunk)
        drop_old_chunks(chunk_dir, set(chunks))
        nbytes = sum((chunk_dir / f"{c}.gguf").stat().st_size for c in set(chunks))
        return Bake(chunks, new, round(bake_seconds, 3), round(convert_seconds, 3), nbytes)

    bake.write = write  # the shared bias adapter uses the same writer
    return bake


def drop_old_chunks(chunk_dir: Path, keep: set[str], limit: int = KEPT_CHUNKS) -> None:
    """Delete the least recently used chunk files beyond ``limit``; never one the note uses."""
    spare = [p for p in chunk_dir.glob("*.gguf") if p.name != BIAS_FILE and p.stem not in keep]
    spare.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for path in spare[max(0, limit - len(keep)) :]:
        path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--note", required=True, help="path of the private note file this node watches")
    parser.add_argument("--d2l-repo", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--hub-url", default=os.environ.get("POTLUCK_HUB_URL"), help="publish adapters here")
    parser.add_argument("--node-url", default=os.environ.get("POTLUCK_NODE_URL"), help="this node's own URL")
    args = parser.parse_args()

    key = os.environ.get("POTLUCK_KEY", "")
    if not key:
        sys.exit("POTLUCK_KEY is not set")

    state = NodeState(args.name, key, args.note)
    server = DualStackServer(("::", args.port), make_handler(state))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    state.stage = "loading model"
    from potluck.d2l_cpu import D2LCpu

    runtime = D2LCpu(args.checkpoint, args.base_model, args.d2l_repo)
    state.load_seconds = dict(runtime.timings.seconds)
    chunk_dir = Path(args.note).resolve().parent / "chunks"
    bake = d2l_baker(runtime, chunk_dir)
    bias_path = chunk_dir / BIAS_FILE
    if runtime.head_bias is not None:
        bake.write(runtime.head_bias, bias_path)

    publish = http_publisher(args.hub_url, key, args.name, chunk_dir, args.node_url) if args.hub_url else None
    agent = NodeAgent(args.note, bake, publish)
    if args.hub_url and bias_path.is_file():
        threading.Thread(target=_publish_bias_until_done, args=(args.hub_url, key, bias_path), daemon=True).start()
    state.agent = agent
    state.stage = "watching note"
    print(json.dumps({"node": args.name, "ready": True, "load_seconds": state.load_seconds}), flush=True)
    agent.run_forever()


def _publish_bias_until_done(hub_url: str, key: str, path: Path) -> None:
    while True:
        try:
            publish_bias(hub_url, key, path.read_bytes())
            return
        except (urllib.error.URLError, OSError):
            time.sleep(RETRY_PUBLISH_SECONDS)


if __name__ == "__main__":
    main()
