"""Proof that Doc-to-LoRA runs on a Sprite's CPU alone.

For each (note, question, expected) case: ask plain Gemma, bake the note into
an adapter, ask again with only the adapter. The answer is graded by exact
substring match and every stage is timed. Prints one JSON report.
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
    parser.add_argument("--d2l-repo", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--cases", type=int, default=None, help="grade only the first N facts")
    parser.add_argument("--merge", action="store_true", help="also ask every question against all adapters merged")
    args = parser.parse_args()

    import torch

    from potluck.d2l_cpu import D2LCpu, peak_rss_gb
    from potluck.facts import SINGLE_FACTS as CASES, is_correct

    started = time.perf_counter()
    runtime = D2LCpu(args.checkpoint, args.base_model, args.d2l_repo)
    report = {
        "machine": {
            "cpu_count": os.cpu_count(),
            "arch": platform.machine(),
            "cuda": torch.cuda.is_available(),
            "torch": torch.__version__,
            "threads": torch.get_num_threads(),
        },
        "checkpoint": args.checkpoint,
        "trained_base": runtime.trained_base_name,
        "lora": {
            "targets": list(runtime.target_modules),
            "rank": runtime.rank,
            "scaling": runtime.scaling,
            "layers": len(runtime.layer_indices),
        },
        "load_seconds": dict(runtime.timings.seconds),
        "rss_after_load_gb": peak_rss_gb(),
        "cases": [],
    }

    def timed(fn, *a, **k):
        t0 = time.perf_counter()
        out = fn(*a, **k)
        return out, round(time.perf_counter() - t0, 2)

    cases = CASES[: args.cases]
    baked = [timed(runtime.bake, note) for note, _, _ in cases]
    report["rss_after_bake_gb"] = peak_rss_gb()
    print(json.dumps({"bake_seconds": [s for _, s in baked]}), file=sys.stderr, flush=True)
    runtime.release_hypernet()

    adapters = []
    for (note, question, expected), (adapter, bake_s) in zip(cases, baked):
        base, base_s = timed(runtime.answer, question, None, args.max_new_tokens)
        adapters.append(adapter)
        tuned, tuned_s = timed(runtime.answer, question, [adapter], args.max_new_tokens)
        report["cases"].append(
            {
                "note": note,
                "question": question,
                "expected": expected,
                "base_answer": base,
                "base_correct": is_correct(expected, base),
                "adapter_answer": tuned,
                "adapter_correct": is_correct(expected, tuned),
                "bake_seconds": bake_s,
                "base_answer_seconds": base_s,
                "adapter_answer_seconds": tuned_s,
                "adapter_mb": round(adapter.nbytes() / 1e6, 2),
                "note_tokens": int(runtime._ctx_ids(note).shape[1]),
            }
        )
        print(json.dumps(report["cases"][-1], ensure_ascii=False), file=sys.stderr, flush=True)

    if args.merge and len(adapters) > 1:
        merged = []
        for note, question, expected in cases:
            text, secs = timed(runtime.answer, question, adapters, args.max_new_tokens)
            merged.append(
                {"question": question, "answer": text, "correct": is_correct(expected, text), "seconds": secs}
            )
        report["merged"] = merged

    report["peak_rss_gb"] = peak_rss_gb()
    report["total_seconds"] = round(time.perf_counter() - started, 1)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
