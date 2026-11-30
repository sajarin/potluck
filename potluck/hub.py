"""Potluck hub: collects adapters from households and answers with any subset of them.

The hub never receives a note. It holds one quantised Gemma in llama.cpp plus
one adapter file per note line ("chunk") of every household, and each question
says whose adapters to use. A household sends a list of chunk ids and uploads
only the chunk files the hub does not have yet, so changing one line of a note
costs one small upload.

The host agent lives here too: Claude, reached through a Sprites connector,
plans across households by asking their adapters, and plans again when a
household's adapters change.

Run as a Sprite service:

    python -m potluck.hub --server <llama-server> --model <base.gguf> --data ~/potluck-hub

The deployment key is read from the POTLUCK_KEY environment variable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler
from pathlib import Path

from potluck.facts import CASES, is_correct
from potluck.host import EFFORT, MODEL, HostCancelled, HostFailed, HostUnavailable, claude_client, run_host
from potluck.httpkit import KEY_HEADER, DualStackServer, HttpError, read_body, read_json, require_key, send, send_json

NODE_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,31}$")
CHUNK_ID = re.compile(r"^[0-9a-f]{16}$")
MAX_CHUNK_BYTES = 16 * 1024 * 1024
MAX_CHUNKS_PER_NODE = 8  # the D2L checkpoint was trained on up to 8 chunks combined
MAX_NODES = 8
MAX_QUESTION_CHARS = 300
MAX_GOAL_CHARS = 600
MAX_EXAM_ROWS = 12
ANSWER_TOKENS = 24
ORPHAN_SECONDS = 3600.0  # an uploaded chunk no node lists is kept this long
HOST_ANSWER_TOKENS = 48  # room for one note line read back in a sentence
# Asked of each line adapter on its own, to label that line on the host agent's menu.
TOPIC_QUESTION = "What is the text about? Answer in a few words."
TOPIC_TOKENS = 16
GGUF_MAGIC = b"GGUF"
GGUF_HEAD_BYTES = 1 << 20  # far more than an adapter's header
# Byte widths of GGUF metadata scalars and of the plain tensor types an adapter is made of.
_GGUF_SCALAR_BYTES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_GGUF_TENSOR_BYTES = {0: 4, 1: 2, 24: 1, 25: 2, 26: 4, 27: 8, 28: 8, 30: 2}


def gguf_complete(head: bytes, total: int) -> bool:
    """True when a GGUF file of ``total`` bytes that starts with ``head`` holds every tensor it declares.

    An upload that stops part-way still starts like a GGUF file, and llama.cpp
    refuses to start with one. So the header is read and the tensors' extents
    are compared with the file's length before a file is stored or loaded.
    """
    position = 4

    def take(layout: str) -> int:
        nonlocal position
        (value,) = struct.unpack_from(layout, head, position)
        position += struct.calcsize(layout)
        return value

    def skip(count: int) -> bytes:
        nonlocal position
        if count < 0 or position + count > len(head):
            raise struct.error("header runs past the bytes given")
        position += count
        return head[position - count : position]

    def value(kind: int) -> bytes:
        if kind in _GGUF_SCALAR_BYTES:
            return skip(_GGUF_SCALAR_BYTES[kind])
        if kind == 8:  # string
            return skip(take("<Q"))
        if kind == 9:  # array
            inner, count = take("<I"), take("<Q")
            if inner in _GGUF_SCALAR_BYTES:
                skip(_GGUF_SCALAR_BYTES[inner] * count)
            else:
                for _ in range(min(count, len(head))):
                    value(inner)
            return b""
        raise struct.error("unknown metadata type")

    try:
        if head[:4] != GGUF_MAGIC:
            return False
        take("<I")  # version
        tensors, pairs = take("<Q"), take("<Q")
        if tensors > 65536 or pairs > 65536:
            return False
        alignment = 32
        for _ in range(pairs):
            key = skip(take("<Q"))
            kind = take("<I")
            raw = value(kind)
            if key == b"general.alignment" and kind == 4:
                alignment = int.from_bytes(raw, "little") or 32
        end = 0
        for _ in range(tensors):
            skip(take("<Q"))  # name
            elements = 1
            for _ in range(take("<I")):
                elements *= take("<Q")
            kind, offset = take("<I"), take("<Q")
            if kind not in _GGUF_TENSOR_BYTES:
                return False
            end = max(end, offset + elements * _GGUF_TENSOR_BYTES[kind])
        if not tensors:
            return total >= position
        start = -(-position // alignment) * alignment
        return total >= start + end
    except struct.error:
        return False


def gguf_file_complete(path: Path) -> bool:
    try:
        with path.open("rb") as file:
            return gguf_complete(file.read(GGUF_HEAD_BYTES), path.stat().st_size)
    except OSError:
        return False
WEB_DIR = Path(__file__).resolve().parent / "web"


@dataclass
class NodeAdapter:
    name: str
    version: int
    chunks: list[str] = field(default_factory=list)  # chunk ids in note order
    enabled: bool = True
    note_sha: str = ""
    bake_seconds: float | None = None
    received_at: float = 0.0
    adapter_mb: float = 0.0
    url: str = ""


@dataclass
class ExamRow:
    question: str
    expected: str
    node: str = ""  # the household this question is asked of; empty means every household that is on


# (node, question) -> chunk ids the node chose for the question, or None when it could not be asked
RouteFn = Callable[[NodeAdapter, str], "list[str] | None"]


def http_router(key: str, timeout: float = 4.0) -> RouteFn:
    """Ask a household's own Sprite which of its note lines a question is about.

    Only that Sprite can read the note. It replies with chunk ids, not text.
    """

    def route(node: NodeAdapter, question: str) -> list[str] | None:
        if not node.url:
            return None
        request = urllib.request.Request(
            f"{node.url.rstrip('/')}/route",
            data=json.dumps({"question": question}).encode(),
            headers={KEY_HEADER: key, "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                chunks = json.loads(response.read()).get("chunks")
        except (urllib.error.URLError, OSError, ValueError):
            return None
        return chunks if isinstance(chunks, list) else None

    return route


def default_exam() -> list[ExamRow]:
    return [ExamRow(question, expected, node) for node, question, expected in CASES]


class Hub:
    """Adapter registry plus the llama.cpp process that answers with them.

    ``make_server(adapter_paths)`` returns an object with ``start() -> seconds``,
    ``stop()``, ``answer(question, adapter_ids, max_new_tokens)`` and
    ``rss_gb()``; in production that is ``potluck.llama_serve.LlamaServer``.
    ``find_client()`` returns an ``anthropic.Anthropic`` for the host agent.
    """

    def __init__(
        self,
        data_dir: str | Path,
        make_server: Callable[[list[Path]], object],
        find_client: Callable[[], object] = claude_client,
        *,
        route: RouteFn | None = None,
        host_model: str = MODEL,
        host_effort: str = EFFORT,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.adapter_dir = self.data_dir / "adapters"
        self.adapter_dir.mkdir(parents=True, exist_ok=True)
        self._state_path = self.data_dir / "state.json"
        self._make_server = make_server
        self._lock = threading.RLock()
        self._server = None
        self._loaded: list[str] = []  # chunk ids in llama.cpp adapter order, after the bias adapter
        self._bias_loaded = False
        self.nodes: dict[str, NodeAdapter] = {}
        self.exam: list[ExamRow] = default_exam()
        self.revision = 0
        self.reload_seconds: float | None = None
        self.events: deque[dict] = deque(maxlen=40)

        self._route = route
        self._find_client = find_client
        self._client = None
        self._host_model = host_model
        self._host_effort = host_effort
        self._plan_lock = threading.Lock()
        self._score_lock = threading.Lock()
        self._scores: dict[tuple, dict] = {}  # (revision, households) -> last grading
        self._topics: dict[str, str] = {}  # chunk id -> the small model's own label for that line
        self._plan: dict | None = None  # the run shown on the page
        self._plan_base: dict | None = None  # goal, text and latest answers of the last finished run
        self._plan_token = 0  # raised to supersede a running plan
        self._plan_stale = False
        self._restore()

    # -- persistence ---------------------------------------------------------

    @property
    def bias_path(self) -> Path:
        return self.adapter_dir / "_bias.gguf"

    def _chunk_path(self, chunk: str) -> Path:
        return self.adapter_dir / f"c-{chunk}.gguf"

    def _restore(self) -> None:
        try:
            saved = json.loads(self._state_path.read_text())
        except (OSError, ValueError):
            return
        for raw in saved.get("nodes", []):
            try:
                node = NodeAdapter(**raw)
            except TypeError:
                continue  # written by an older layout
            if node.chunks and all(gguf_file_complete(self._chunk_path(c)) for c in node.chunks):
                self.nodes[node.name] = node
        topics = saved.get("topics", {})
        if isinstance(topics, dict):
            self._topics = {c: str(t) for c, t in topics.items() if isinstance(c, str) and CHUNK_ID.match(c)}
        try:
            rows = [ExamRow(**row) for row in saved.get("exam", [])]
        except TypeError:
            rows = []
        if rows:
            self.exam = rows

    def _save(self) -> None:
        used = {c for node in self.nodes.values() for c in node.chunks}
        self._topics = {c: t for c, t in self._topics.items() if c in used}
        payload = {
            "nodes": [asdict(n) for n in self.nodes.values()],
            "exam": [asdict(r) for r in self.exam],
            "topics": self._topics,
        }
        temporary = self._state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
        os.replace(temporary, self._state_path)

    def _event(self, kind: str, text: str, node: str = "") -> None:
        self.events.appendleft({"at": time.time(), "kind": kind, "node": node, "text": text})

    def _changed(self) -> None:
        self.revision += 1
        self._save()

    # -- llama.cpp lifecycle -------------------------------------------------

    def reload(self) -> float:
        """Restart llama.cpp with the current adapter files; returns seconds."""
        with self._lock:
            started = time.perf_counter()
            if self._server is not None:
                self._server.stop()
            chunks = list(dict.fromkeys(c for name in sorted(self.nodes) for c in self.nodes[name].chunks))
            bias = gguf_file_complete(self.bias_path)
            paths = ([self.bias_path] if bias else []) + [self._chunk_path(c) for c in chunks]
            self._server = self._make_server(paths)
            self._server.start()
            self._loaded = chunks
            self._bias_loaded = bias
            self.reload_seconds = round(time.perf_counter() - started, 2)
            return self.reload_seconds

    def stop(self) -> None:
        with self._lock:
            if self._server is not None:
                self._server.stop()
                self._server = None

    # -- adapters ------------------------------------------------------------

    @staticmethod
    def _check_gguf(data: bytes) -> None:
        if len(data) > MAX_CHUNK_BYTES:
            raise HttpError(413, "adapter too large")
        if data[:4] != GGUF_MAGIC:
            raise HttpError(400, "adapter is not a GGUF file")
        if not gguf_complete(data[:GGUF_HEAD_BYTES], len(data)):
            raise HttpError(400, "adapter file is incomplete")

    def _write(self, path: Path, data: bytes) -> None:
        temporary = path.with_suffix(".part")
        temporary.write_bytes(data)
        os.replace(temporary, path)

    def put_bias(self, data: bytes) -> dict:
        """Store the bias adapter shared by every node (same bytes from each)."""
        self._check_gguf(data)
        with self._lock:
            digest = hashlib.sha256(data).hexdigest()
            if self.bias_path.is_file() and hashlib.sha256(self.bias_path.read_bytes()).hexdigest() == digest:
                return {"changed": False}
            self._write(self.bias_path, data)
            seconds = self.reload()
            self._event("bias", f"shared bias adapter loaded, llama.cpp restarted in {seconds} s")
            self._changed()
            return {"changed": True, "reload_seconds": seconds}

    def put_chunk(self, chunk: str, data: bytes) -> dict:
        """Store one chunk file. It is used once a node's adapter list names it."""
        if not CHUNK_ID.match(chunk):
            raise HttpError(400, "chunk id must be 16 hex characters")
        self._check_gguf(data)
        with self._lock:
            self._write(self._chunk_path(chunk), data)
        return {"stored": chunk}

    def put_adapter(
        self,
        name: str,
        chunks: list[str],
        *,
        version: int = 0,
        note_sha: str = "",
        bake_seconds: float | None = None,
        url: str = "",
    ) -> dict:
        """Make a node answerable with these chunks, or say which chunk files are missing."""
        if not NODE_NAME.match(name):
            raise HttpError(400, "node name must be lowercase letters, digits and dashes")
        if not chunks or len(chunks) > MAX_CHUNKS_PER_NODE or not all(isinstance(c, str) and CHUNK_ID.match(c) for c in chunks):
            raise HttpError(400, f"chunks must be 1 to {MAX_CHUNKS_PER_NODE} chunk ids")
        with self._lock:
            previous = self.nodes.get(name)
            if previous is None and len(self.nodes) >= MAX_NODES:
                raise HttpError(409, f"hub already has {MAX_NODES} nodes")
            missing = [c for c in dict.fromkeys(chunks) if not gguf_file_complete(self._chunk_path(c))]
            if missing:
                return {"node": name, "missing": missing}
            same = previous is not None and previous.chunks == chunks
            self.nodes[name] = NodeAdapter(
                name=name,
                version=version,
                chunks=list(chunks),
                enabled=previous.enabled if previous else True,
                note_sha=note_sha[:12],
                bake_seconds=bake_seconds,
                received_at=time.time(),
                adapter_mb=round(sum(self._chunk_path(c).stat().st_size for c in chunks) / 1e6, 2),
                url=url[:200],
            )
            if same:  # a restarted node sending what the hub already answers with
                self._save()
                return {"node": name, "version": version, "missing": [], "reload_seconds": 0.0, "revision": self.revision}
            try:
                seconds = self.reload()
            except Exception:
                # llama.cpp refused the new set. Put the old one back and forget the new
                # files, so that the node's next try uploads them again.
                if previous is None:
                    del self.nodes[name]
                else:
                    self.nodes[name] = previous
                self._drop_chunks(chunks)
                self.reload()
                raise HttpError(502, "llama.cpp could not load these adapters; send them again") from None
            if previous is not None:
                self._drop_chunks(previous.chunks)
            self._drop_unused_chunks()
            fresh = len(set(chunks) - set(previous.chunks)) if previous else len(chunks)
            baked = f", baked in {bake_seconds} s" if bake_seconds is not None else ""
            self._event(
                "adapter",
                f"v{version}: {fresh} new of {len(chunks)} note lines{baked}, llama.cpp restarted in {seconds} s",
                name,
            )
            self._changed()
            result = {"node": name, "version": version, "missing": [], "reload_seconds": seconds, "revision": self.revision}
        self._replan_after_change(name)
        return result

    def _drop_chunks(self, chunks: list[str]) -> None:
        """Delete these chunk files unless some node still answers with them."""
        used = {c for node in self.nodes.values() for c in node.chunks}
        for chunk in set(chunks) - used:
            self._chunk_path(chunk).unlink(missing_ok=True)

    def _drop_unused_chunks(self, older_than: float = ORPHAN_SECONDS) -> None:
        """Delete files no node lists, once they are old.

        A node uploads its files before it lists them, so a fresh unused file
        is usually an upload in progress and must be left alone.
        """
        used = {c for node in self.nodes.values() for c in node.chunks}
        cutoff = time.time() - older_than
        for path in self.adapter_dir.glob("c-*.gguf"):
            if path.stem.removeprefix("c-") not in used and path.stat().st_mtime < cutoff:
                path.unlink(missing_ok=True)

    def set_enabled(self, name: str, enabled: bool) -> dict:
        with self._lock:
            node = self.nodes.get(name)
            if node is None:
                raise HttpError(404, "unknown node")
            node.enabled = bool(enabled)
            self._event("toggle", "switched on" if node.enabled else "switched off", name)
            self._plan_stale = self._plan is not None
            self._changed()
            return {"node": name, "enabled": node.enabled, "revision": self.revision}

    def set_exam(self, rows: list[dict]) -> dict:
        cleaned = []
        for row in rows[:MAX_EXAM_ROWS]:
            question = str(row.get("question", "")).strip()[:MAX_QUESTION_CHARS]
            expected = str(row.get("expected", "")).strip()[:MAX_QUESTION_CHARS]
            node = str(row.get("node", "")).strip()
            if question and expected:
                cleaned.append(ExamRow(question, expected, node if NODE_NAME.match(node) else ""))
        if not cleaned:
            raise HttpError(400, "exam needs at least one question with an expected answer")
        with self._lock:
            self.exam = cleaned
            self._changed()
            return {"rows": len(cleaned), "revision": self.revision}

    # -- answering -----------------------------------------------------------

    def _adapter_ids(self, nodes: list[str] | None, only: list[str] | None = None) -> tuple[list[int], list[str], int]:
        """llama.cpp adapter ids for the requested nodes (default: every enabled node).

        ``only`` narrows the answer to those chunks. Returns the ids, the nodes
        used and the number of line adapters among the ids.
        """
        names = sorted(self.nodes)
        wanted = [n for n in names if self.nodes[n].enabled] if nodes is None else [n for n in names if n in set(nodes)]
        offset = 1 if self._bias_loaded else 0
        chunks = [c for n in wanted for c in self.nodes[n].chunks if c in self._loaded]
        if only is not None and any(c in chunks for c in only):
            chunks = [c for c in chunks if c in set(only)]
        ids = list(dict.fromkeys(offset + self._loaded.index(c) for c in chunks))
        if not ids:
            return [], [], 0  # plain Gemma: the bias adapter only accompanies real adapters
        return ([0] if self._bias_loaded else []) + ids, wanted, len(ids)

    def ask(
        self, question: str, nodes: list[str] | None = None, max_new_tokens: int = ANSWER_TOKENS, line: int = 0
    ) -> dict:
        """Answer with the chosen households' adapters.

        With ``line`` (1 is the first note line) and exactly one household, only
        that line's adapter is used. Otherwise a question for exactly one
        household is first routed: that household's Sprite names the note lines
        the question is about, and only their adapters are used. If it cannot
        be reached, all of its lines are.
        """
        question = question.strip()
        if not question or len(question) > MAX_QUESTION_CHARS:
            raise HttpError(400, f"question must be 1 to {MAX_QUESTION_CHARS} characters")
        only, chunk = None, ""
        node = self.nodes.get(nodes[0]) if nodes is not None and len(nodes) == 1 else None
        if line:
            if node is None or not isinstance(line, int) or not 1 <= line <= len(node.chunks):
                raise HttpError(400, "line must name one note line of one household")
            chunk = node.chunks[line - 1]
            only = [chunk]
        elif self._route is not None and node is not None:
            only = self._route(node, question)  # a network call: made before taking the lock
        with self._lock:
            if self._server is None:
                self.reload()
            ids, used, lines = self._adapter_ids(nodes, only)
            answer = self._server.answer(question, ids, max_new_tokens)
            return {
                "question": question,
                "answer": answer.text,
                "nodes": used,
                "line": line if chunk and lines == 1 else 0,
                "chunk": chunk if lines == 1 else "",
                "lines_used": lines,
                "lines_total": sum(len(self.nodes[n].chunks) for n in used),
                "routed": not chunk and only is not None and lines > 0,
                "seconds": answer.seconds,
                "tokens_per_second": answer.tokens_per_second,
            }

    def menu(self) -> dict[str, list[str]]:
        """For each household that is on, the small model's own label for each of its note lines.

        A label is the model's answer, with that one line's adapter on, to
        "what is the text about". It is made once per line and kept.
        """
        with self._lock:
            wanted = {n: list(self.nodes[n].chunks) for n in sorted(self.nodes) if self.nodes[n].enabled}
        menu = {}
        for name, chunks in wanted.items():
            entries = []
            for number, chunk in enumerate(chunks, 1):
                label = self._topics.get(chunk)
                if label is None:
                    try:
                        label = self.ask(TOPIC_QUESTION, [name], TOPIC_TOKENS, line=number)["answer"]
                    except HttpError:  # the note changed while the menu was being read
                        label = ""
                    label = " ".join(label.split())[:120] or "(no label)"
                    with self._lock:
                        self._topics[chunk] = label
                entries.append(label)
            menu[name] = entries
        with self._lock:
            self._save()
        return menu

    def score(self, nodes: list[str] | None = None) -> dict:
        """Ask every exam question and grade the answers.

        A row that names a household is asked with only that household's
        adapters, and with none when the household is off (or not in ``nodes``).
        """
        wanted = None if nodes is None else tuple(sorted(set(nodes)))
        # One grading at a time. A page that asks again while one is running waits
        # and is given the same result, instead of queueing the exam once more.
        with self._score_lock:
            with self._lock:
                revision = self.revision
                cached = self._scores.get((revision, wanted))
                if cached is not None:
                    return cached
                on = [n for n in sorted(self.nodes) if (self.nodes[n].enabled if wanted is None else n in wanted)]
                exam = list(self.exam)
            started = time.perf_counter()
            rows = []
            for row in exam:  # the lock is taken per question, so the page and the host agent are not shut out
                use = on if not row.node else ([row.node] if row.node in on else [])
                result = self.ask(row.question, use)
                rows.append({**result, "node": row.node, "expected": row.expected, "correct": is_correct(row.expected, result["answer"])})
            score = {
                "rows": rows,
                "correct": sum(r["correct"] for r in rows),
                "total": len(rows),
                "nodes": on,
                "seconds": round(time.perf_counter() - started, 2),
                "revision": revision,
            }
            with self._lock:
                if self.revision == revision:  # nothing changed while grading
                    self._scores = {key: value for key, value in self._scores.items() if key[0] == revision}
                    self._scores[(revision, wanted)] = score
            return score

    # -- host agent ----------------------------------------------------------

    def start_plan(self, goal: str, *, trigger: str = "asked", changed: tuple[str, ...] = ()) -> dict:
        """Start the host agent on a goal in the background; a running plan is superseded.

        ``changed`` names households whose adapters changed since the last
        finished plan. The agent then keeps the other households' answers and
        asks only where it needs to.
        """
        goal = goal.strip()
        if not goal or len(goal) > MAX_GOAL_CHARS:
            raise HttpError(400, f"goal must be 1 to {MAX_GOAL_CHARS} characters")
        with self._plan_lock:
            # An update starts from the last finished plan. Which lines changed since then is
            # worked out from the adapters when the run starts, so an update that was cut
            # short by another change loses nothing.
            base = self._plan_base if changed and self._plan_base and self._plan_base["goal"] == goal else None
            pending = sorted(changed) if base else []
            self._plan_token += 1
            run = {
                "id": self._plan_token,
                "goal": goal,
                "trigger": trigger,
                "changed": pending,
                "menu": {},
                "status": "running",
                "steps": [],
                "text": "",
                "error": "",
                "model": self._host_model,
                "started_at": time.time(),
                "seconds": None,
                "llm_seconds": None,
                "turns": 0,
            }
            self._plan = run
            self._plan_stale = False
        threading.Thread(target=self._run_plan, args=(run, base), daemon=True).start()
        return {"plan": run["id"]}

    def _replan_after_change(self, name: str) -> None:
        with self._plan_lock:
            goal = self._plan["goal"] if self._plan else ""
        if goal:
            self.start_plan(goal, trigger=f"{name}'s note changed", changed=(name,))

    def _run_plan(self, run: dict, base: dict | None) -> None:
        def superseded() -> bool:
            return self._plan_token != run["id"]

        try:
            if self._client is None:
                self._client = self._find_client()
            with self._lock:
                names = sorted(self.nodes)
                off = [n for n in names if not self.nodes[n].enabled]
                chunks = {n: list(self.nodes[n].chunks) for n in names if self.nodes[n].enabled}
            menu = self.menu()
            kept, changed_lines = [], {}
            if base:
                # Lines whose adapters are the ones the earlier plan read keep their answers.
                for name, now in chunks.items():
                    before = base["chunks"].get(name, [])
                    fresh = [number for number, chunk in enumerate(now, 1) if chunk not in before]
                    if fresh or set(before) - set(now):
                        changed_lines[name] = fresh
                for step in base["steps"]:
                    now = chunks.get(step["household"], [])
                    if step.get("chunk") in now:
                        kept.append({**step, "line": now.index(step["chunk"]) + 1})
                    elif not step.get("chunk") and step["household"] in chunks and step["household"] not in changed_lines:
                        kept.append(step)
            run["changed"] = sorted(changed_lines)
            run["menu"] = menu
            result = run_host(
                run["goal"],
                list(chunks),
                self._client,
                lambda question, household, line: self.ask(question, [household], HOST_ANSWER_TOKENS, line=line),
                menu=menu,
                off=off,
                previous={"text": base["text"], "steps": kept} if base and changed_lines else None,
                changed_lines=changed_lines,
                model=self._host_model,
                effort=self._host_effort,
                on_step=run["steps"].append,
                cancelled=superseded,
            )
        except HostCancelled:
            run["status"] = "superseded"
            return
        except HostUnavailable as error:
            self._client = None  # look the connector up again next time
            run.update(status="failed", error=str(error))
            return
        except HostFailed as error:
            run.update(status="failed", error=str(error))
            return
        except Exception:
            run.update(status="failed", error="the host agent stopped unexpectedly")
            return
        run.update(text=result.text, seconds=result.seconds, llm_seconds=result.llm_seconds, turns=result.turns, model=result.model)
        with self._plan_lock:
            if superseded():
                run["status"] = "superseded"
                return
            carried = kept if base and changed_lines else []
            self._plan_base = {"goal": run["goal"], "text": result.text, "steps": carried + list(run["steps"]), "chunks": chunks}
            run["status"] = "done"
        self._event("plan", f"plan written from {len(run['steps'])} questions to the adapters in {result.seconds} s ({run['trigger']})")

    def plan_state(self) -> dict | None:
        with self._plan_lock:
            if self._plan is None:
                return None
            return {**self._plan, "steps": list(self._plan["steps"]), "stale": self._plan_stale, "now": time.time()}

    def state(self) -> dict:
        with self._lock:
            server = self._server
            state = {
                "revision": self.revision,
                "nodes": [asdict(self.nodes[n]) for n in sorted(self.nodes)],
                "exam": [asdict(r) for r in self.exam],
                "bias_loaded": self._bias_loaded,
                "reload_seconds": self.reload_seconds,
                "server_rss_gb": server.rss_gb() if server is not None else 0.0,
                "events": list(self.events),
            }
        state["plan"] = self.plan_state()
        return state


def make_handler(hub: Hub, key: str) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "potluck-hub"

        def log_message(self, *args) -> None:
            pass

        def _route(self, method: str) -> None:
            try:
                self._dispatch(method)
            except HttpError as error:
                send_json(self, error.status, {"error": error.message})
            except Exception:
                send_json(self, 500, {"error": "internal error"})

        def _nodes_field(self, payload: dict) -> list[str] | None:
            nodes = payload.get("nodes")
            if nodes is None:
                return None
            if not isinstance(nodes, list) or not all(isinstance(n, str) for n in nodes):
                raise HttpError(400, "nodes must be a list of node names")
            return nodes

        def _dispatch(self, method: str) -> None:
            path = self.path.split("?", 1)[0]
            if method == "GET" and path in ("/", "/index.html"):
                send(self, 200, (WEB_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
                return
            if method == "GET" and path == "/health":
                send_json(self, 200, {"ok": True})
                return
            require_key(self, key)
            if method == "GET" and path == "/api/state":
                send_json(self, 200, hub.state())
            elif method == "PUT" and path == "/api/bias":
                send_json(self, 200, hub.put_bias(read_body(self, MAX_CHUNK_BYTES)))
            elif method == "PUT" and path.startswith("/api/chunks/"):
                send_json(self, 200, hub.put_chunk(path.removeprefix("/api/chunks/"), read_body(self, MAX_CHUNK_BYTES)))
            elif method == "PUT" and path.startswith("/api/nodes/") and path.endswith("/adapter"):
                self._put_adapter(path.removeprefix("/api/nodes/").removesuffix("/adapter"))
            elif method == "POST" and path.startswith("/api/nodes/"):
                enabled = read_json(self).get("enabled")
                if not isinstance(enabled, bool):
                    raise HttpError(400, "enabled must be true or false")
                send_json(self, 200, hub.set_enabled(path.removeprefix("/api/nodes/"), enabled))
            elif method == "POST" and path == "/api/ask":
                payload = read_json(self)
                line = payload.get("line", 0)
                if not isinstance(line, int) or isinstance(line, bool):
                    raise HttpError(400, "line must be a number")
                send_json(self, 200, hub.ask(str(payload.get("question", "")), self._nodes_field(payload), line=line))
            elif method == "POST" and path == "/api/plan":
                send_json(self, 200, hub.start_plan(str(read_json(self).get("goal", ""))))
            elif method == "POST" and path == "/api/score":
                send_json(self, 200, hub.score(self._nodes_field(read_json(self))))
            elif method == "PUT" and path == "/api/exam":
                rows = read_json(self).get("rows")
                if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
                    raise HttpError(400, "rows must be a list of {question, expected, node}")
                send_json(self, 200, hub.set_exam(rows))
            else:
                raise HttpError(404, "not found")

        def _put_adapter(self, name: str) -> None:
            payload = read_json(self)
            chunks = payload.get("chunks")
            if not isinstance(chunks, list):
                raise HttpError(400, "chunks must be a list of chunk ids")
            version = payload.get("version")
            seconds = payload.get("bake_seconds")
            send_json(
                self,
                200,
                hub.put_adapter(
                    name,
                    chunks,
                    version=version if isinstance(version, int) else 0,
                    note_sha=str(payload.get("note_sha", "")),
                    bake_seconds=float(seconds) if isinstance(seconds, (int, float)) else None,
                    url=str(payload.get("url", "")),
                ),
            )

        def do_GET(self) -> None:
            self._route("GET")

        def do_PUT(self) -> None:
            self._route("PUT")

        def do_POST(self) -> None:
            self._route("POST")

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True, help="path to the llama-server binary")
    parser.add_argument("--model", required=True, help="base model GGUF")
    parser.add_argument("--data", required=True, help="directory for received adapters and hub state")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--llama-port", type=int, default=8089)
    args = parser.parse_args()

    key = os.environ.get("POTLUCK_KEY", "")
    if not key:
        sys.exit("POTLUCK_KEY is not set")

    from potluck.llama_serve import LlamaServer

    data = Path(args.data)
    data.mkdir(parents=True, exist_ok=True)

    def make_server(adapters: list[Path]) -> LlamaServer:
        return LlamaServer(args.server, args.model, adapters, port=args.llama_port, log_path=data / "llama-server.log")

    hub = Hub(
        data,
        make_server,
        route=http_router(key),
        host_model=os.environ.get("POTLUCK_HOST_MODEL") or MODEL,
        host_effort=os.environ.get("POTLUCK_HOST_EFFORT") or EFFORT,
    )
    seconds = hub.reload()
    print(json.dumps({"hub": "ready", "llama_start_seconds": seconds, "nodes": sorted(hub.nodes)}), flush=True)
    server = DualStackServer(("::", args.port), make_handler(hub, key))
    # A service stop sends TERM; exit through the finally block so llama.cpp stops too.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        server.serve_forever()
    finally:
        hub.stop()


if __name__ == "__main__":
    main()
