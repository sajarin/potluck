"""Host agent loop with a scripted stand-in for Claude: no network."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from potluck.host import (  # noqa: E402
    GATEWAY_ADDS_THE_KEY,
    HostCancelled,
    HostFailed,
    HostUnavailable,
    claude_client,
    opening_message,
    run_host,
)

HOUSEHOLDS = ["maya", "sam"]


def use(call_id: str, household: str, question: str, line: int = 1):
    given = {"household": household, "line": line, "question": question}
    return SimpleNamespace(type="tool_use", id=call_id, name="ask_household", input=given)


def text(body: str):
    return SimpleNamespace(type="text", text=body)


def reply(*blocks, stop: str | None = None):
    stop = stop or ("tool_use" if any(b.type == "tool_use" for b in blocks) else "end_turn")
    return SimpleNamespace(content=list(blocks), stop_reason=stop)


class FakeClaude:
    """Returns scripted replies and records every request it was sent."""

    def __init__(self, *replies) -> None:
        self.replies = list(replies)
        self.requests: list[dict] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **request):
        self.requests.append({**request, "messages": list(request["messages"])})
        return self.replies.pop(0)


MENU = {"maya": ["A family road trip.", "Driving at night."], "sam": ["Sam's flight landing."]}


def knowledge(question: str, household: str, line: int) -> dict:
    facts = {
        ("sam", 1, "What time does Sam's flight land?"): "6:40 pm",
        ("maya", 2, "Who can drive at night?"): "Jon can drive at night.",
    }
    return {"answer": facts.get((household, line, question), "I do not know."), "seconds": 0.6, "line": line, "chunk": f"{household}-{line}"}


def test_host_asks_households_then_plans_and_claude_only_sees_answers():
    claude = FakeClaude(
        reply(use("t1", "sam", "What time does Sam's flight land?"), use("t2", "maya", "Who can drive at night?", line=2)),
        reply(text("## Plan\n- Jon picks Sam up at 6:40 pm.")),
    )
    seen = []
    run = run_host("Plan the pickup.", HOUSEHOLDS, claude, knowledge, menu=MENU, off=["delphine"], on_step=seen.append)
    assert run.text == "## Plan\n- Jon picks Sam up at 6:40 pm."
    assert [(s["household"], s["answer"]) for s in run.steps] == [("sam", "6:40 pm"), ("maya", "Jon can drive at night.")]
    assert seen == run.steps and run.turns == 2
    assert [(s["line"], s["chunk"]) for s in run.steps] == [(1, "sam-1"), (2, "maya-2")]

    first, second = claude.requests
    opening = first["messages"][0]["content"]
    # Claude starts from the goal and the menu: one label per note line, never a note.
    assert opening.startswith("Plan the pickup.") and "maya\n  1. A family road trip.\n  2. Driving at night." in opening
    assert "sam\n  1. Sam's flight landing." in opening
    schema = first["tools"][0]["input_schema"]
    assert schema["properties"]["household"]["enum"] == HOUSEHOLDS and schema["required"] == ["household", "line", "question"]
    assert "maya, sam" in first["system"] and "switched their adapters off: delphine" in first["system"]
    assert first["fallbacks"] == "default" and first["output_config"] == {"effort": "medium"}
    # Both answers go back in one user turn, matched to the calls that asked for them.
    assert second["messages"][-1] == {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": "6:40 pm"},
            {"type": "tool_result", "tool_use_id": "t2", "content": "Jon can drive at night."},
        ],
    }


def test_unknown_household_bad_line_and_spent_budget_are_errors_that_ask_nothing():
    asked = []

    def ask(question, household, line):
        asked.append((household, line))
        return {"answer": "x", "seconds": 0.1}

    claude = FakeClaude(
        reply(use("t1", "ghost", "Who?"), use("t2", "sam", "Nine?", line=9), use("t3", "sam", "One?"), use("t4", "sam", "Two?", line=0)),
        reply(text("done")),
    )
    run = run_host("Plan.", HOUSEHOLDS, claude, ask, menu=MENU, max_questions=1)
    results = claude.requests[1]["messages"][-1]["content"]
    assert asked == [("sam", 1)] and len(run.steps) == 1
    assert [r.get("is_error", False) for r in results] == [True, True, False, True]
    assert "lines 1 to 1" in results[1]["content"] and "No questions left" in results[3]["content"]


def test_an_update_lists_the_changed_lines_and_the_answers_that_still_hold():
    previous = {
        "text": "## Plan\n- Maya drives at 6:40 pm.",
        "steps": [{"household": "maya", "line": 2, "question": "Who can drive at night?", "answer": "Jon", "seconds": 0.5}],
    }
    message = opening_message("Plan the pickup.", MENU, previous, {"sam": [1]})
    assert "these note lines changed: sam line 1." in message
    assert "- maya line 2: Who can drive at night? -> Jon" in message
    assert "Maya drives at 6:40 pm." in message and "## What changed" in message and "1. Sam's flight landing." in message
    assert opening_message("Plan the pickup.", None, previous, {}) == "Plan the pickup."
    assert "sam (lines were removed)" in opening_message("Plan.", MENU, previous, {"sam": []})


def test_refusal_cut_off_and_cancel_end_the_run():
    with pytest.raises(HostFailed, match="declined"):
        run_host("Plan.", HOUSEHOLDS, FakeClaude(reply(stop="refusal")), knowledge)
    with pytest.raises(HostFailed, match="cut off"):
        run_host("Plan.", HOUSEHOLDS, FakeClaude(reply(text("## Pl"), stop="max_tokens")), knowledge)
    claude = FakeClaude(reply(use("t1", "sam", "One?")), reply(text("never reached")))
    with pytest.raises(HostCancelled):
        run_host("Plan.", HOUSEHOLDS, claude, knowledge, cancelled=lambda: len(claude.requests) > 0)
    assert len(claude.requests) == 1


def test_client_comes_from_the_anthropic_connector_and_holds_no_real_key(tmp_path):
    listing = tmp_path / "list.json"
    listing.write_text(json.dumps({"connections": [{"provider": "custom_api", "gateway_base_url": "https://gw/custom/1"}]}))
    with pytest.raises(HostUnavailable, match="no Anthropic connector"):
        claude_client(listing.as_uri())
    listing.write_text(json.dumps({"connections": [{"provider": "anthropic", "gateway_base_url": "https://gw.example/anthropic/abc/"}]}))
    client = claude_client(listing.as_uri())
    assert str(client.base_url).rstrip("/") == "https://gw.example/anthropic/abc"
    assert client.api_key == GATEWAY_ADDS_THE_KEY
    with pytest.raises(HostUnavailable, match="not reachable"):
        claude_client((tmp_path / "missing.json").as_uri())
