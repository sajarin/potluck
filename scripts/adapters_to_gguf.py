"""Convert every adapter listed in a bake manifest to a llama.cpp LoRA file.

Reads ``manifest.json`` written by ``scripts/bake_notes.py`` and writes one
``.gguf`` next to each ``.safetensors`` adapter, including the shared bias
adapter. Needs numpy, safetensors and gguf; no PyTorch.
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
    parser.add_argument("--dir", required=True, help="directory holding manifest.json and the adapters")
    parser.add_argument("--arch", default="gemma2", help="general.architecture of the base GGUF")
    args = parser.parse_args()

    from potluck.gguf_lora import load_adapter_file, write_gguf_lora

    directory = Path(args.dir)
    manifest = json.loads((directory / "manifest.json").read_text())
    names = [entry["file"] for entry in manifest["adapters"]]
    if manifest.get("head_bias"):
        names.insert(0, manifest["head_bias"])

    report = []
    for name in names:
        source = directory / name
        target = source.with_suffix(".gguf")
        started = time.perf_counter()
        size = write_gguf_lora(
            target,
            load_adapter_file(source),
            scaling=manifest["scaling"],
            layer_indices=manifest["layer_indices"],
            arch=args.arch,
            name=f"potluck {source.stem}",
        )
        report.append({"file": target.name, "mb": round(size / 1e6, 2), "seconds": round(time.perf_counter() - started, 3)})
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
