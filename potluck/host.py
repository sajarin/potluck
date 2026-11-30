"""Potluck host: a coordinator agent that plans by questioning households' adapters.

The host reasons with Claude, reached through a Sprites connector, but it holds
no knowledge of its own about anyone's notes. It is given a menu (one rough
label per note line, written by the small model from that line's adapter) and
one tool: put one short question to the local Gemma with one line's adapter
switched on. Claude therefore sees labels, questions and short answers, never
a note.

A connector is called at ``<gateway_base_url>/v1/messages`` with no real
credential: the gateway recognises the calling Sprite and adds the provider
key itself, so no API key ever exists on this machine.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import anthropic

GATEWAY_LIST_URL = "https://api.sprites.dev/v1/gateway/list"
MODEL = "claude-opus-5-5"
EFFORT = "medium"
MAX_TOKENS = 16000
MAX_QUESTIONS = 48
MAX_QUESTION_CHARS = 200
# If Claude declines a request, the API reruns it on a fallback model in the same call.
FALLBACK_BETA = "server-side-fallback-2026-07-01"
# The SDK refuses to send a request without a credential. The gateway replaces
# this value with the real key, which is stored with the connector.
GATEWAY_ADDS_THE_KEY = "added-by-the-sprites-gateway"

# (question, household, line) -> {"answer": str, "seconds": float, optionally "line", "chunk", "lines_used", "lines_total"}
# line is the number of a menu entry, or 0 to let the household's own machine pick the lines.
AskFn = Callable[[str, str, int], dict]
READ_LINE = "What does the text say?"

SYSTEM_PROMPT = """You coordinate a family gathering. Each household keeps its own notes on its own machine and \
has not shared them with you or with anyone else. What each machine does share is a set of adapters: small \
weight files, one for each line of its notes, that teach a local language model (Gemma, 2 billion parameters) \
what that line says. Your only way to learn anything about a household is the ask_household tool. It puts one \
question to that small model with one line's adapter switched on and returns its short answer.

You are given a menu for each household, with one numbered entry per note line. The small model wrote each \
entry itself, from that line's adapter alone, when it was asked what the text is about. An entry is a rough \
label: it can be vague or partly wrong. Use it to decide which lines to ask, not as a fact.

The small model is a recall device, not a reasoner. With one line's adapter on, the question \
"What does the text say?" returns that line in a sentence. This is the most dependable thing you can ask, so \
read each line with it before anything else; do not try to learn a line from its label. The model can still \
drop or change a detail. So when a fact carries weight in the plan (a time, a day, an allergy, who can drive, \
how long something takes) confirm it by asking the same line a second, specific question that names the person \
or thing, for example "What time does Sam's flight land?". Ask who, what, when, where or how-long questions. \
Never ask a question that can be answered yes or no ("Can Jon drive at night?"): the small model gets those \
wrong even when it has just read the line correctly, so ask "Who can drive at night?" instead. If a reading and \
its confirmation disagree, say so in the plan instead of choosing one. The model knows nothing beyond the one line it was given and nothing about other \
households. Asked about something that line does not cover, it still answers, with a guess. So only ask a line \
about what its own reading mentioned, and treat an answer that does not fit its question as unknown.

If you cannot tell which entry holds something, pass line 0: the household's own machine then picks the lines \
that share words with your question. That is less dependable than asking a line directly.

Ask many questions in one turn rather than one at a time. They are answered in order, about two seconds each. \
You have {max_questions} questions in total, which is enough to read every line once and confirm what matters.

Households you can ask: {households}.
{off_line}
Build the plan from the answers alone. People will act on it, so every time, name and constraint in it should \
trace back to an answer you received. Where the answers leave a gap or disagree, say so in the plan instead of \
filling the gap in. Look for the dependencies between households: one household's need that another can meet, \
things that must happen in a certain order, and food that someone at the table cannot eat.

Write the plan for a shared family page that people read on a phone. Use plain text with these section \
headings, each on its own line starting with "## ", and short "- " bullet lines under them:
## Plan (what happens when, in time order, with who does it and why that person; start each bullet with the \
day and time, like "Wed 2:00 to 5:00 pm:")
## Food (who brings what, the oven order if it matters, and every clash with a diet or allergy)
## Watch out (risks and anything that must happen first)
## Still unknown (what you asked about and could not establish; leave the section out if there is nothing)
Keep it short enough to read in a minute. Do not describe how you found things out."""

OFF_LINE = (
    "Households that have switched their adapters off: {off}. You cannot ask them, so plan around the gap and "
    "say what is missing because of it.\n"
)

MENU_HEADING = "Menu (one entry per note line, written by the small model from that line's adapter):"

UPDATE_REQUEST = """{goal}

This is an update to an earlier plan. Since that plan was made, these note lines changed: {changed}. Read them \
again with "What does the text say?" and confirm what the plan relies on. The other lines have not changed, and \
their earlier answers below still hold, so do not ask them again unless the change raises a new question for \
them.

Start the new plan with a section "## What changed" that says in one or two bullets what is different and what \
that does to the plan. Then give the full updated plan in the usual sections.

{menu}

Earlier answers that still hold:
{answers}

Earlier plan:
{plan}"""


class HostUnavailable(Exception):
    """No usable Claude connector; safe to show to the caller."""


class HostFailed(Exception):
    """Claude or the gateway could not finish the run; safe to show to the caller."""


class HostCancelled(Exception):
    """The run was superseded before it finished."""


@dataclass
class HostRun:
    text: str = ""
    steps: list[dict] = field(default_factory=list)
    model: str = MODEL
    turns: int = 0
    llm_seconds: float = 0.0
    seconds: float = 0.0


def system_prompt(households: Sequence[str], off: Sequence[str] = (), max_questions: int = MAX_QUESTIONS) -> str:
    return SYSTEM_PROMPT.format(
        households=", ".join(households) or "none",
        off_line=OFF_LINE.format(off=", ".join(off)) if off else "",
        max_questions=max_questions,
    )


def menu_text(menu: dict[str, list[str]] | None) -> str:
    if not menu:
        return ""
    lines = [MENU_HEADING]
    for household, entries in menu.items():
        lines.append(household)
        lines.extend(f"  {number}. {entry}" for number, entry in enumerate(entries, 1))
    return "\n".join(lines)


def changed_text(changed_lines: dict[str, list[int]]) -> str:
    parts = []
    for household, numbers in changed_lines.items():
        if numbers:
            parts.append(f"{household} line{'s' if len(numbers) > 1 else ''} {', '.join(str(n) for n in numbers)}")
        else:
            parts.append(f"{household} (lines were removed)")
    return "; ".join(parts)


def opening_message(
    goal: str,
    menu: dict[str, list[str]] | None = None,
    previous: dict | None = None,
    changed_lines: dict[str, list[int]] | None = None,
) -> str:
    """The request Claude starts from: the goal and the menu, plus what an earlier run learned.

    ``previous`` holds the earlier plan's text and the answers that still
    hold; the caller has already left out answers from lines that changed.
    """
    listing = menu_text(menu)
    if not previous or not changed_lines:
        return f"{goal}\n\n{listing}" if listing else goal
    answers = "\n".join(
        f"- {s['household']} line {s.get('line') or '?'}: {s['question']} -> {s['answer']}" for s in previous["steps"]
    )
    return UPDATE_REQUEST.format(
        goal=goal,
        changed=changed_text(changed_lines),
        menu=listing,
        answers=answers or "- none",
        plan=previous["text"] or "(none)",
    )


def ask_tool(households: Sequence[str]) -> dict:
    return {
        "name": "ask_household",
        "description": (
            "Ask the local model one short question with one line of one household's notes switched on. "
            "Returns the model's answer in a sentence. The answer comes only from that line's adapter."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "household": {"type": "string", "enum": list(households), "description": "Whose notes to ask."},
                "line": {
                    "type": "integer",
                    "description": "Number of the menu entry to ask. 0 lets the household's machine pick the lines.",
                },
                "question": {"type": "string", "description": 'One question, for example "What does the text say?".'},
            },
            "required": ["household", "line", "question"],
            "additionalProperties": False,
        },
    }


def _create(client, **request):
    """One Messages call, with failures turned into text that is safe to show on the page."""
    try:
        return client.beta.messages.create(**request)
    except anthropic.RateLimitError:
        raise HostFailed("Claude is rate limited; try again in a minute") from None
    except (anthropic.AuthenticationError, anthropic.PermissionDeniedError):
        raise HostFailed("the connector refused this Sprite; check its access under Sprites, Connectors") from None
    except anthropic.BadRequestError as error:
        raise HostFailed(f"Claude rejected the request: {error.message}") from None
    except anthropic.APIStatusError as error:
        raise HostFailed(f"the connector returned HTTP {error.status_code}") from None
    except anthropic.APIConnectionError:
        raise HostFailed("the connector gateway is not reachable") from None


def _tool_result(call, content: str, *, error: bool = False) -> dict:
    result = {"type": "tool_result", "tool_use_id": call.id, "content": content}
    if error:
        result["is_error"] = True
    return result


def run_host(
    goal: str,
    households: Sequence[str],
    client,
    ask: AskFn,
    *,
    menu: dict[str, list[str]] | None = None,
    off: Sequence[str] = (),
    previous: dict | None = None,
    changed_lines: dict[str, list[int]] | None = None,
    model: str = MODEL,
    effort: str = EFFORT,
    max_questions: int = MAX_QUESTIONS,
    on_step: Callable[[dict], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> HostRun:
    """Let Claude question the households' line adapters until it can write the plan.

    ``client`` is an ``anthropic.Anthropic``. ``menu`` maps each household to
    its entries, one per note line. ``previous`` and ``changed_lines`` turn the
    run into an update: Claude is given the earlier answers that still hold and
    is told which lines to read again.
    """

    def check() -> None:
        if cancelled is not None and cancelled():
            raise HostCancelled()

    started = time.perf_counter()
    run = HostRun(model=model)
    request = {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "system": system_prompt(households, off, max_questions),
        "output_config": {"effort": effort},
        "betas": [FALLBACK_BETA],
        "fallbacks": "default",
    }
    if households:
        request["tools"] = [ask_tool(households)]
    messages: list[dict] = [{"role": "user", "content": opening_message(goal, menu, previous, changed_lines)}]

    while True:
        check()
        called = time.perf_counter()
        response = _create(client, messages=messages, **request)
        run.llm_seconds += time.perf_counter() - called
        run.turns += 1
        if response.stop_reason == "refusal":
            raise HostFailed("Claude declined this request")
        if response.stop_reason == "max_tokens":
            raise HostFailed("Claude's reply was cut off before the plan was finished")
        # Returned whole: thinking blocks must go back exactly as they arrived.
        messages.append({"role": "assistant", "content": response.content})
        if response.stop_reason == "pause_turn":
            continue
        calls = [block for block in response.content if block.type == "tool_use"]
        if not calls:
            run.text = "\n".join(block.text for block in response.content if block.type == "text").strip()
            break

        results = []
        for call in calls:
            check()
            given = call.input if isinstance(call.input, dict) else {}
            household = given.get("household")
            question = str(given.get("question", "")).strip()
            line = given.get("line", 0)
            lines = len(menu[household]) if menu and household in menu else None
            if call.name != "ask_household" or household not in households or not question:
                results.append(_tool_result(call, "Unknown household or empty question.", error=True))
            elif not isinstance(line, int) or isinstance(line, bool) or line < 0 or (lines is not None and line > lines):
                results.append(_tool_result(call, f"{household} has lines 1 to {lines}; 0 lets its machine pick.", error=True))
            elif len(run.steps) >= max_questions:
                results.append(_tool_result(call, "No questions left. Write the plan from what you have.", error=True))
            else:
                answer = ask(question[:MAX_QUESTION_CHARS], household, line)
                step = {
                    "household": household,
                    "line": answer.get("line", line),
                    "question": question[:MAX_QUESTION_CHARS],
                    "answer": answer["answer"],
                    "seconds": answer["seconds"],
                    "lines_used": answer.get("lines_used"),
                    "lines_total": answer.get("lines_total"),
                    "chunk": answer.get("chunk", ""),
                }
                run.steps.append(step)
                if on_step is not None:
                    on_step(step)
                results.append(_tool_result(call, answer["answer"] or "(no answer)"))
        messages.append({"role": "user", "content": results})

    run.llm_seconds = round(run.llm_seconds, 2)
    run.seconds = round(time.perf_counter() - started, 2)
    return run


def claude_client(list_url: str = GATEWAY_LIST_URL) -> anthropic.Anthropic:
    """An Anthropic client that reaches Claude through this Sprite's connector.

    Raises ``HostUnavailable`` when the Sprite was not granted an Anthropic
    connector, which is the state of a fresh Sprite.
    """
    try:
        with urllib.request.urlopen(list_url, timeout=15) as response:
            listing = json.loads(response.read())
    except (urllib.error.URLError, OSError, ValueError):
        raise HostUnavailable("the Sprites connector gateway is not reachable from here") from None
    connections = listing.get("connections", []) if isinstance(listing, dict) else []
    for connection in connections:
        if connection.get("provider") == "anthropic" and connection.get("gateway_base_url"):
            return anthropic.Anthropic(
                base_url=connection["gateway_base_url"].rstrip("/"),
                api_key=GATEWAY_ADDS_THE_KEY,
                timeout=180.0,
            )
    raise HostUnavailable("no Anthropic connector is granted to this Sprite; add one under Sprites, Connectors")
