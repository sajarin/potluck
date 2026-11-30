"""Proof that llama.cpp answers from D2L adapters as well as PyTorch does.

Loads one quantised Gemma and every GGUF adapter into ``llama-server``, then
grades four situations with the same exact-match rule as ``scripts/smoke.py``:

* plain Gemma (no adapter);
* each note's adapter alone;
* all adapters together;
* all adapters except one (the question for the missing note must fail).

Standard library only. Prints one JSON report.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True, help="path to the llama-server binary")
    parser.add_argument("--model", required=True, help="base model GGUF")
    parser.add_argument("--adapters-dir", required=True, help="directory with manifest.json and .gguf adapters")
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--no-mmap", action="store_true")
    parser.add_argument("--log", default=None, help="file for llama-server output")
    args = parser.parse_args()

    from potluck.facts import is_correct
    from potluck.llama_serve import LlamaServer, gemma_prompt

    directory = Path(args.adapters_dir)
    manifest = json.loads((directory / "manifest.json").read_text())
    notes = manifest["adapters"]
    files = [directory / Path(entry["file"]).with_suffix(".gguf").name for entry in notes]
    bias = [directory / Path(manifest["head_bias"]).with_suffix(".gguf").name] if manifest.get("head_bias") else []

    server = LlamaServer(args.server, args.model, bias + files, mmap=not args.no_mmap, log_path=args.log)
    started = time.perf_counter()
    start_seconds = server.start()
    try:
        loaded = server.loaded_adapters()
        # The shared bias adapter rides along with every note, as in D2L's combine_lora.
        bias_ids = list(range(len(bias)))
        note_ids = [len(bias) + i for i in range(len(notes))]

        def ask(entry: dict, ids: list[int]) -> dict:
            answer = server.answer(entry["question"], ids, args.max_new_tokens)
            return {
                "question": entry["question"],
                "answer": answer.text,
                "correct": is_correct(entry["expected"], answer.text),
                "seconds": answer.seconds,
                "tokens": answer.tokens,
                "tokens_per_second": answer.tokens_per_second,
            }

        report = {
            "machine": {"cpu_count": os.cpu_count(), "arch": platform.machine()},
            "model": str(args.model),
            "model_gb": round(Path(args.model).stat().st_size / 1e9, 2),
            "mmap": not args.no_mmap,
            "start_seconds": start_seconds,
            "adapters": [{"id": a["id"], "file": Path(a["path"]).name, "server_scale": a["scale"]} for a in loaded],
            "prompt_tokens": server.tokenize(gemma_prompt(notes[0]["question"])),
            "base": [ask(entry, []) for entry in notes],
            "single": [ask(entry, bias_ids + [note_ids[i]]) for i, entry in enumerate(notes)],
            "merged": [ask(entry, bias_ids + note_ids) for entry in notes],
            "one_node_off": [],
        }
        for off, entry in enumerate(notes):
            remaining = bias_ids + [n for i, n in enumerate(note_ids) if i != off]
            report["one_node_off"].append(
                {"off": entry["file"], "answers": [ask(other, remaining) for other in notes]}
            )
        report["server_rss_gb"] = server.rss_gb()
    finally:
        server.stop()

    restart = time.perf_counter()
    report["restart_seconds"] = server.start()
    server.stop()
    report["restart_total_seconds"] = round(time.perf_counter() - restart, 2)

    def score(rows: list[dict]) -> str:
        return f"{sum(r['correct'] for r in rows)}/{len(rows)}"

    report["scores"] = {
        "base": score(report["base"]),
        "single": score(report["single"]),
        "merged": score(report["merged"]),
        # With one node off, exactly that node's question should fail.
        "one_node_off": [
            {
                "off": case["off"],
                "missing_fact_forgotten": not case["answers"][i]["correct"],
                "other_facts_kept": score([a for j, a in enumerate(case["answers"]) if j != i]),
            }
            for i, case in enumerate(report["one_node_off"])
        ],
    }
    report["total_seconds"] = round(time.perf_counter() - started, 1)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
