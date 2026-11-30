"""Choose which note lines a question is about, on the machine that holds the note.

A household's adapters answer best a few at a time: with all eight line
adapters of a note switched on, facts from different lines get mixed up. So
before the hub answers a question for a household, it asks that household's
Sprite which of its lines to use. The Sprite matches the question's words
against its note and replies with chunk ids, never with text.

Plain word overlap, weighted so that a word found in few lines counts for more
than one found in most of them (a name, usually). Standard library only.
"""

from __future__ import annotations

import math
import re

MAX_LINES = 3
# A line must score at least this share of the best line's score to be used too.
KEEP_SHARE = 0.6
STOP_WORDS = frozenset(
    "a an and any are at be by can could do does did for from has have her his how in is it its many much of on or "
    "s she he than that the their them there they this to was what when where which who whom whose why will with "
    "would your you not no anyone someone".split()
)
SUFFIXES = ("ing", "ed", "es", "s", "e")


def stems(text: str) -> set[str]:
    """Lowercase words with common endings cut off: "drives" and "driving" both become "driv"."""
    found = set()
    for word in re.findall(r"[a-z0-9]+(?::[0-9]+)?", text.lower().replace("'s", " ")):
        if word in STOP_WORDS:
            continue
        for suffix in SUFFIXES:
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                word = word[: -len(suffix)]
                break
        found.add(word)
    return found


def route(question: str, lines: list[str], limit: int = MAX_LINES) -> list[int]:
    """Indexes of the lines to answer ``question`` with, best first.

    When the question shares no telling word with the note, every line is
    returned: the note as a whole is then the best guess.
    """
    wanted = stems(question)
    line_stems = [stems(line) for line in lines]
    count = len(lines)
    seen_in = {stem: sum(stem in s for s in line_stems) for stem in wanted}
    scores = [sum(math.log(1 + count / seen_in[stem]) for stem in wanted & s) for s in line_stems]
    # A word found in most lines (the household's own name, usually) says nothing about which line is meant.
    telling = {stem for stem in wanted if 0 < seen_in[stem] <= count / 2}
    best = max(scores, default=0.0)
    if best <= 0 or not telling:
        return list(range(count))
    ranked = sorted(range(count), key=lambda i: (-scores[i], i))
    return [i for i in ranked[:limit] if scores[i] >= KEEP_SHARE * best]
