"""Hub behaviour with stand-ins for llama.cpp and Claude: no model, no network beyond localhost."""

from __future__ import annotations

import json
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from potluck.host import HostUnavailable  # noqa: E402
from potluck.httpkit import HttpError  # noqa: E402
from potluck.hub import TOPIC_QUESTION, Hub, make_handler  # noqa: E402
from potluck.llama_serve import Answer  # noqa: E402

GGUF = b"GGUF" + struct.pack("<IQQ", 3, 0, 0)  # the smallest complete GGUF file: no metadata, no tensors
A1, A2, B1, C1 = "a1".ljust(16, "0"), "a2".ljust(16, "0"), "b1".ljust(16, "0"), "c1".ljust(16, "0")


class FakeLlama:
    """Answers with the names of the adapter files it was asked to use."""

    started: list[list[str]] = []

    def __init__(self, adapters: list[Path]) -> None:
        self.adapters = [a.name for a in adapters]
        self.running = False

    def start(self) -> float:
        self.running = True
        FakeLlama.started.append(self.adapters)
        return 0.01

    def stop(self) -> None:
        self.running = False

    def answer(self, question: str, adapter_ids: list[int], max_new_tokens: int = 24) -> Answer:
        assert self.running
        used = ",".join(self.adapters[i] for i in adapter_ids) or "plain"
        return Answer(text=f"{question} -> {used}", seconds=0.5, tokens=3, tokens_per_second=6.0)

    def rss_gb(self) -> float:
        return 2.5


def no_claude():
    raise HostUnavailable("no Anthropic connector is granted to this Sprite")


@pytest.fixture
def hub(tmp_path):
    FakeLlama.started = []
    return Hub(tmp_path, FakeLlama, no_claude)


def give(hub: Hub, name: str, *chunks: str, **details) -> dict:
    for chunk in chunks:
        hub.put_chunk(chunk, GGUF + chunk.encode())
    return hub.put_adapter(name, list(chunks), **details)


def test_new_adapters_restart_llama_with_bias_first_then_chunks_by_household(hub):
    give(hub, "sam", B1, version=1)
    hub.put_bias(GGUF + b"bias")
    give(hub, "maya", A1, A2, version=4, bake_seconds=2.6)
    assert FakeLlama.started[-1] == ["_bias.gguf", f"c-{A1}.gguf", f"c-{A2}.gguf", f"c-{B1}.gguf"]
    assert hub.revision == 3
    assert hub.state()["nodes"][0]["version"] == 4 and hub.state()["nodes"][0]["chunks"] == [A1, A2]


def test_adapter_list_waits_for_missing_chunk_files(hub):
    hub.put_chunk(A1, GGUF)
    assert hub.put_adapter("maya", [A1, A2]) == {"node": "maya", "missing": [A2]}
    assert hub.nodes == {} and FakeLlama.started == []
    hub.put_chunk(A2, GGUF)
    assert hub.put_adapter("maya", [A1, A2])["missing"] == []
    assert hub.nodes["maya"].chunks == [A1, A2]


def test_same_chunks_again_restart_nothing_and_unused_chunk_files_are_dropped(hub):
    give(hub, "maya", A1, A2, version=1)
    restarts = len(FakeLlama.started)
    assert hub.put_adapter("maya", [A1, A2], version=2)["reload_seconds"] == 0.0
    assert len(FakeLlama.started) == restarts and hub.nodes["maya"].version == 2
    hub.put_chunk(C1, GGUF)
    hub.put_adapter("maya", [A1, C1], version=3)  # one line changed
    files = sorted(p.name for p in hub.adapter_dir.glob("c-*.gguf"))
    assert files == [f"c-{A1}.gguf", f"c-{C1}.gguf"]


def test_same_bias_twice_does_not_restart(hub):
    assert hub.put_bias(GGUF)["changed"] is True
    restarts = len(FakeLlama.started)
    assert hub.put_bias(GGUF)["changed"] is False
    assert len(FakeLlama.started) == restarts


def test_ask_uses_enabled_households_and_bias_only_with_real_adapters(hub):
    hub.put_bias(GGUF)
    give(hub, "maya", A1, A2)
    give(hub, "sam", B1)
    assert hub.ask("q")["answer"] == f"q -> _bias.gguf,c-{A1}.gguf,c-{A2}.gguf,c-{B1}.gguf"
    hub.set_enabled("maya", False)
    assert hub.ask("q")["answer"] == f"q -> _bias.gguf,c-{B1}.gguf"
    assert hub.ask("q", ["maya"])["answer"] == f"q -> _bias.gguf,c-{A1}.gguf,c-{A2}.gguf"
    assert hub.ask("q", [])["answer"] == "q -> plain"
    hub.set_enabled("sam", False)
    assert hub.ask("q")["answer"] == "q -> plain"


def test_a_question_for_one_household_uses_only_the_lines_its_sprite_names(tmp_path):
    asked = []

    def route(node, question):
        asked.append((node.name, question))
        return {"flight?": [A2], "stale?": ["f" * 16], "down?": None}.get(question, [A1, A2])

    hub = Hub(tmp_path, FakeLlama, no_claude, route=route)
    give(hub, "maya", A1, A2)
    give(hub, "sam", B1)
    one = hub.ask("flight?", ["maya"])
    assert one["answer"] == f"flight? -> c-{A2}.gguf" and (one["lines_used"], one["lines_total"], one["routed"]) == (1, 2, True)
    # Ids the hub does not hold (the note changed a moment ago) and an unreachable node both mean: use every line.
    assert hub.ask("stale?", ["maya"])["answer"] == f"stale? -> c-{A1}.gguf,c-{A2}.gguf"
    down = hub.ask("down?", ["maya"])
    assert down["answer"] == f"down? -> c-{A1}.gguf,c-{A2}.gguf" and down["routed"] is False
    # Several households at once are not routed, and plain Gemma asks nobody.
    assert hub.ask("all?")["lines_used"] == 3 and hub.ask("none?", [])["lines_used"] == 0
    assert [name for name, _ in asked] == ["maya", "maya", "maya"]


def test_score_asks_each_row_of_its_own_household_only(hub):
    give(hub, "maya", A1)
    give(hub, "sam", B1)
    hub.set_exam(
        [
            {"node": "maya", "question": "Who?", "expected": A1},
            {"node": "sam", "question": "When?", "expected": B1},
            {"node": "sam", "question": "What?", "expected": A1},  # maya's adapter must not answer for sam
            {"question": "Any?", "expected": f"c-{A1}.gguf,c-{B1}.gguf"},
        ]
    )
    score = hub.score()
    assert [row["correct"] for row in score["rows"]] == [True, True, False, True]
    assert score["nodes"] == ["maya", "sam"]
    hub.set_enabled("sam", False)
    assert [row["correct"] for row in hub.score()["rows"]] == [True, False, False, False]
    assert hub.score([])["correct"] == 0


def test_bad_uploads_are_rejected(hub):
    hub.put_chunk(A1, GGUF)
    with pytest.raises(HttpError):
        hub.put_adapter("Maya Chen", [A1])
    with pytest.raises(HttpError):
        hub.put_adapter("maya", [])
    with pytest.raises(HttpError):
        hub.put_adapter("maya", [A1] * 9)
    with pytest.raises(HttpError):
        hub.put_adapter("maya", ["../../etc/passwd"])
    with pytest.raises(HttpError):
        hub.put_chunk("not-a-chunk-id", GGUF)
    with pytest.raises(HttpError):
        hub.put_chunk(A2, b"not a gguf file")
    with pytest.raises(HttpError):
        hub.set_enabled("ghost", True)
    with pytest.raises(HttpError):
        hub.ask("   ")
    with pytest.raises(HttpError):
        hub.set_exam([{"question": "", "expected": ""}])
    assert hub.nodes == {}


def test_state_survives_a_restart(tmp_path):
    first = Hub(tmp_path, FakeLlama, no_claude)
    give(first, "maya", A1, A2, version=7)
    first.set_enabled("maya", False)
    first.set_exam([{"node": "maya", "question": "Q", "expected": "E"}])
    second = Hub(tmp_path, FakeLlama, no_claude)
    assert second.nodes["maya"].version == 7 and second.nodes["maya"].chunks == [A1, A2]
    assert second.nodes["maya"].enabled is False
    assert (second.exam[0].expected, second.exam[0].node) == ("E", "maya")


# -- host agent ---------------------------------------------------------------


def use(call_id: str, household: str, question: str, line: int = 1):
    given = {"household": household, "line": line, "question": question}
    return SimpleNamespace(type="tool_use", id=call_id, name="ask_household", input=given)


def reply(*blocks):
    stop = "tool_use" if any(b.type == "tool_use" for b in blocks) else "end_turn"
    return SimpleNamespace(content=list(blocks), stop_reason=stop)


class FakeClaude:
    def __init__(self, *replies) -> None:
        self.replies = list(replies)
        self.requests: list[dict] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **request):
        self.requests.append({**request, "messages": list(request["messages"])})
        return self.replies.pop(0)


def finished(hub: Hub, plan_id: int | None = None) -> dict:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        plan = hub.plan_state()
        if plan and plan["status"] != "running" and (plan_id is None or plan["id"] >= plan_id):
            return plan
        time.sleep(0.01)
    raise AssertionError("plan did not finish")


def test_plan_asks_one_line_at_a_time_and_replans_only_what_changed(tmp_path):
    claude = FakeClaude(
        reply(use("t1", "sam", "When does Sam land?"), use("t2", "maya", "Who drives?", line=2)),
        reply(SimpleNamespace(type="text", text="## Plan\n- Maya drives.")),
        reply(use("t3", "sam", "When does Sam land now?")),
        reply(SimpleNamespace(type="text", text="## What changed\n- Later flight.")),
    )
    hub = Hub(tmp_path, FakeLlama, lambda: claude)
    give(hub, "maya", A1, A2)
    give(hub, "sam", B1)
    assert hub.state()["plan"] is None

    hub.start_plan("Plan the pickup.")
    plan = finished(hub)
    assert plan["status"] == "done" and plan["text"] == "## Plan\n- Maya drives." and plan["trigger"] == "asked"
    # The menu is the small model's own answer about each line, one line's adapter at a time.
    assert plan["menu"] == {
        "maya": [f"{TOPIC_QUESTION} -> c-{A1}.gguf", f"{TOPIC_QUESTION} -> c-{A2}.gguf"],
        "sam": [f"{TOPIC_QUESTION} -> c-{B1}.gguf"],
    }
    assert "  2. " + plan["menu"]["maya"][1] in claude.requests[0]["messages"][0]["content"]
    # Each question was answered with only the named line's adapter file.
    assert [s["answer"] for s in plan["steps"]] == [f"When does Sam land? -> c-{B1}.gguf", f"Who drives? -> c-{A2}.gguf"]
    assert [(s["line"], s["chunk"]) for s in plan["steps"]] == [(1, B1), (2, A2)]

    hub.put_chunk(C1, GGUF)
    hub.put_adapter("sam", [C1], version=2)  # Sam's note changed
    update = finished(hub, plan["id"] + 1)
    assert update["status"] == "done" and update["trigger"] == "sam's note changed" and update["changed"] == ["sam"]
    assert update["steps"][0]["answer"] == f"When does Sam land now? -> c-{C1}.gguf"
    opening = claude.requests[2]["messages"][0]["content"]
    assert "these note lines changed: sam line 1." in opening
    assert "- maya line 2: Who drives? -> " in opening and "When does Sam land? ->" not in opening and "Maya drives." in opening

    hub.set_enabled("maya", False)
    assert hub.plan_state()["stale"] is True


def test_asking_a_line_uses_that_lines_adapter_alone(hub):
    hub.put_bias(GGUF)
    give(hub, "maya", A1, A2)
    answer = hub.ask("q", ["maya"], line=2)
    assert answer["answer"] == f"q -> _bias.gguf,c-{A2}.gguf" and answer["line"] == 2 and answer["chunk"] == A2
    assert answer["lines_used"] == 1 and answer["routed"] is False
    with pytest.raises(HttpError):
        hub.ask("q", ["maya"], line=3)
    with pytest.raises(HttpError):
        hub.ask("q", None, line=1)


def test_plan_fails_plainly_without_a_connector_and_rejects_an_empty_goal(hub):
    give(hub, "maya", A1)
    with pytest.raises(HttpError):
        hub.start_plan("   ")
    hub.start_plan("Plan dinner.")
    plan = finished(hub)
    assert plan["status"] == "failed" and "no Anthropic connector" in plan["error"]


def _http(url: str, method: str = "GET", data: bytes | None = None, key: str | None = None):
    request = urllib.request.Request(url, data=data, method=method, headers={"X-Potluck-Key": key} if key else {})
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def test_http_api_requires_the_key_and_serves_the_page_without_it(hub):
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(hub, "s3cret"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    listing = json.dumps({"chunks": [A1], "version": 3}).encode()
    try:
        assert _http(f"{base}/api/state")[0] == 401
        assert _http(f"{base}/api/state", key="wrong")[0] == 401
        assert _http(f"{base}/api/chunks/{A1}", "PUT", GGUF)[0] == 401
        assert _http(f"{base}/api/plan", "POST", b'{"goal": "x"}')[0] == 401
        status, page = _http(f"{base}/")
        assert status == 200 and b"Potluck" in page and b"s3cret" not in page
        status, body = _http(f"{base}/api/nodes/maya/adapter", "PUT", listing, "s3cret")
        assert status == 200 and json.loads(body)["missing"] == [A1]
        assert _http(f"{base}/api/chunks/{A1}", "PUT", GGUF, "s3cret")[0] == 200
        status, body = _http(f"{base}/api/nodes/maya/adapter", "PUT", listing, "s3cret")
        assert status == 200 and json.loads(body)["version"] == 3
        status, body = _http(f"{base}/api/ask", "POST", json.dumps({"question": "hi"}).encode(), "s3cret")
        assert status == 200 and json.loads(body)["nodes"] == ["maya"]
        assert _http(f"{base}/api/nodes/maya", "POST", b'{"enabled": false}', "s3cret")[0] == 200
        status, body = _http(f"{base}/api/chunks/{A2}", "PUT", b"junk", "s3cret")
        assert status == 400 and "GGUF" in json.loads(body)["error"]
    finally:
        server.shutdown()


def test_another_households_upload_in_progress_survives_an_adapter_change(hub):
    hub.put_chunk(B1, GGUF)  # sam has sent a file but not yet its list
    give(hub, "maya", A1, A2)
    assert hub._chunk_path(B1).is_file()
    assert hub.put_adapter("sam", [B1])["missing"] == []


def test_adapters_llama_refuses_are_rolled_back_and_asked_for_again(hub):
    give(hub, "maya", A1)

    class Refusing(FakeLlama):
        def start(self) -> float:
            if f"c-{A2}.gguf" in self.adapters:
                raise RuntimeError("llama-server exited with code 1")
            return super().start()

    hub._make_server = Refusing
    hub.put_chunk(A2, GGUF)
    with pytest.raises(HttpError) as refused:
        hub.put_adapter("maya", [A1, A2], version=2)
    assert refused.value.status == 502
    assert hub.nodes["maya"].chunks == [A1] and FakeLlama.started[-1] == [f"c-{A1}.gguf"]
    assert hub.put_adapter("maya", [A1, A2], version=2) == {"node": "maya", "missing": [A2]}


def test_a_file_that_stops_part_way_is_never_stored_or_loaded(hub, tmp_path):
    import numpy as np

    from potluck.gguf_lora import write_gguf_lora
    from potluck.hub import gguf_complete, gguf_file_complete

    whole = tmp_path / "whole.gguf"
    rng = np.random.default_rng(0)
    weights = {"down_proj": {"A": rng.standard_normal((2, 8, 64), dtype=np.float32), "B": rng.standard_normal((2, 8, 16), dtype=np.float32)}}
    write_gguf_lora(whole, weights, scaling=2.0, layer_indices=range(2))
    data = whole.read_bytes()
    assert gguf_complete(data, len(data)) and gguf_file_complete(whole)
    assert not gguf_complete(data[: len(data) - 1], len(data) - 1)
    assert not gguf_complete(data[:40], 40) and not gguf_complete(b"nope", 4)
    with pytest.raises(HttpError):
        hub.put_chunk(A1, data[: len(data) // 2])
    with pytest.raises(HttpError):
        hub.put_bias(data[: len(data) // 2])
    hub.put_chunk(A1, data)
    hub._chunk_path(A2).write_bytes(data[: len(data) // 2])  # left behind by an older hub
    assert hub.put_adapter("maya", [A1, A2]) == {"node": "maya", "missing": [A2]}


def test_the_same_grading_is_not_run_twice_until_something_changes(hub):
    give(hub, "maya", A1)
    hub.set_exam([{"node": "maya", "question": "Who?", "expected": A1}])
    first = hub.score()
    assert hub.score() is first and hub.score([]) is not first
    hub.set_enabled("maya", False)
    again = hub.score()
    assert again is not first and again["rows"][0]["correct"] is False
