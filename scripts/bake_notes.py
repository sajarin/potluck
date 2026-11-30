"""Bake the graded notes into adapters with PyTorch and save them to disk.

Baking needs the hypernetwork and Gemma in PyTorch (about 7.5 GB). Answering
does not: the saved adapters are converted to GGUF and served by llama.cpp, so
this script exits as soon as the adapters are written.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d2l-repo", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    from potluck.d2l_cpu import Adapter, D2LCpu, peak_rss_gb
    from potluck.facts import SINGLE_FACTS as CASES

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runtime = D2LCpu(args.checkpoint, args.base_model, args.d2l_repo)

    manifest = {
        "checkpoint": args.checkpoint,
        "scaling": runtime.scaling,
        "rank": runtime.rank,
        "layer_indices": runtime.layer_indices,
        "target_modules": list(runtime.target_modules),
        "head_bias": None,
        "adapters": [],
    }
    if runtime.head_bias is not None:
        Adapter(runtime.head_bias).save(out_dir / "head_bias.safetensors")
        manifest["head_bias"] = "head_bias.safetensors"

    for index, (note, question, expected) in enumerate(CASES):
        started = time.perf_counter()
        adapter = runtime.bake(note)
        seconds = round(time.perf_counter() - started, 2)
        name = f"note-{index}.safetensors"
        adapter.save(out_dir / name)
        manifest["adapters"].append(
            {"file": name, "note": note, "question": question, "expected": expected, "bake_seconds": seconds}
        )

    manifest["load_seconds"] = dict(runtime.timings.seconds)
    manifest["peak_rss_gb"] = peak_rss_gb()
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
