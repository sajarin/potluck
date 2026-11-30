"""Checks for the llama-server wrapper that need no server and no model."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from potluck.facts import CASES, is_correct  # noqa: E402
from potluck.llama_serve import LlamaServer, gemma_prompt  # noqa: E402


def test_prompt_is_one_trimmed_user_turn_without_bos():
    assert gemma_prompt("  What is the codeword?\n") == (
        "<start_of_turn>user\nWhat is the codeword?<end_of_turn>\n<start_of_turn>model\n"
    )


def test_command_loads_all_adapters_in_one_flag():
    server = LlamaServer("/opt/llama/llama-server", "/m/base.gguf", ["/a/bias.gguf", "/a/note-0.gguf"], port=9001)
    command = server.command()
    assert command[command.index("--lora") + 1] == "/a/bias.gguf,/a/note-0.gguf"
    assert command.count("--lora") == 1
    assert command[command.index("--port") + 1] == "9001"
    assert "--no-mmap" not in command
    assert "--no-mmap" in LlamaServer("/x", "/m.gguf", [], mmap=False).command()
    assert "--lora" not in LlamaServer("/x", "/m.gguf", []).command()


def test_unknown_adapter_id_is_rejected_before_any_request():
    server = LlamaServer("/x", "/m.gguf", ["/a/bias.gguf"])
    with pytest.raises(ValueError):
        server.answer("anything", [3])


def test_grading_is_case_insensitive_substring():
    assert is_correct("purple walrus", "The codeword is Purple Walrus.")
    assert not is_correct("Tromsø", "The launch city is Oslo.")
    assert len(CASES) == 9 and {node for node, _, _ in CASES} == {"maya", "sam", "delphine"}
