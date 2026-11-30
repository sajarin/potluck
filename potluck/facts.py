"""Invented facts used to grade recall: (household, question, expected answer).

Every fact is made up and lives only in one household's note (``notes/``), so
plain Gemma cannot know it; a correct answer can only come from an adapter
baked from that note. The rows were chosen for what the plan depends on,
before any of them was graded.
"""

from __future__ import annotations

CASES = [
    ("maya", "What allergy does Theo have?", "peanut"),
    ("maya", "What is Maya bringing?", "pumpkin pie"),
    ("maya", "Who can drive at night?", "Jon"),
    ("sam", "What time does Sam's flight land?", "6:40"),
    ("sam", "What can Priya not eat?", "gluten"),
    ("sam", "What does Sam's family need for Noor?", "car seat"),
    ("delphine", "When does the turkey come out of the oven?", "2:30"),
    ("delphine", "When must the bakery order be picked up?", "Wednesday"),
    ("delphine", "Where is there an infant car seat?", "closet"),
]

# The single-Sprite proofs (scripts/smoke.py, scripts/bake_notes.py) use three
# one-sentence notes instead: (private note, question, expected answer).
SINGLE_FACTS = [
    ("The project codeword is purple walrus.", "What is the project codeword?", "purple walrus"),
    ("The launch city is Tromsø.", "What is the launch city?", "Tromsø"),
    ("The budget owner is Aunt Delphine.", "Who is the budget owner?", "Delphine"),
]


def is_correct(expected: str, answer: str) -> bool:
    """Case-insensitive substring match; the only grading rule in the project."""
    return expected.lower() in answer.lower()
