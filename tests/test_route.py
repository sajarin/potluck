"""Which note lines a question is about: plain word matching, no model."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from potluck.route import MAX_LINES, route, stems  # noqa: E402

SAM = (Path(__file__).resolve().parent.parent / "notes" / "sam.txt").read_text().splitlines()


def test_a_question_is_routed_to_the_line_that_states_the_fact():
    assert route("What time does Sam's flight land?", SAM)[0] == 1
    assert route("What can Priya not eat?", SAM) == [4]
    assert route("How old is Noor?", SAM)[0] == 6
    assert route("What is Sam's family bringing?", SAM)[0] == 7


def test_word_endings_do_not_matter_but_the_household_name_alone_decides_nothing():
    assert stems("Maya drives; Jon is driving") == {"maya", "driv", "jon"}
    assert route("When is the flight landing?", SAM)[0] == 1
    # "Sam" is in most lines, so it says nothing about which line is meant: use the whole note.
    assert route("What does Sam look like?", SAM) == list(range(len(SAM)))
    assert route("Is there a swimming pool?", SAM) == list(range(len(SAM)))


def test_at_most_three_lines_and_only_ones_close_to_the_best():
    lines = [f"Guest {name} sleeps in the attic." for name in "abcd"] + [f"Dinner {n} is at four." for n in range(5)]
    chosen = route("Who sleeps in the attic?", lines)
    assert len(chosen) == MAX_LINES and all(i < 4 for i in chosen)
    assert route("Which guest is b?", lines) == [1]  # "guest" is in four lines, "b" in one
    assert route("anything", []) == []
