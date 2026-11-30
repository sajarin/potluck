"""Write a Doc-to-LoRA adapter as a llama.cpp LoRA adapter (GGUF).

D2L and llama.cpp describe the same low-rank update in two layouts:

* D2L keeps ``A`` as ``[n_layers, r, d_in]`` and ``B`` as ``[n_layers, r, d_out]``
  and applies ``out + (x @ A.T) @ B * scaling``;
* llama.cpp keeps one pair per weight, ``lora_a`` as ``[r, d_in]`` and ``lora_b``
  as ``[d_out, r]``, and applies ``out + (alpha / r) * lora_b @ lora_a @ x``.

So ``lora_a = A[layer]``, ``lora_b = B[layer].T`` and ``alpha = scaling * r``.
The numbers D2L generated are written unchanged, in float32.

llama.cpp adds every loaded adapter to the same weight, each with its own
scale, which is exactly D2L's rank concatenation: adapters stay separate files
and one request decides which notes the model knows.

This module needs numpy and ``gguf`` only, so the answering machine never
loads PyTorch.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np

# Hugging Face module name -> llama.cpp weight name.
GGUF_WEIGHT = {
    "q_proj": "blk.{layer}.attn_q.weight",
    "k_proj": "blk.{layer}.attn_k.weight",
    "v_proj": "blk.{layer}.attn_v.weight",
    "o_proj": "blk.{layer}.attn_output.weight",
    "gate_proj": "blk.{layer}.ffn_gate.weight",
    "up_proj": "blk.{layer}.ffn_up.weight",
    "down_proj": "blk.{layer}.ffn_down.weight",
}

Weights = dict[str, dict[str, np.ndarray]]


def load_adapter_file(path: str | Path) -> Weights:
    """Read an adapter saved by ``potluck.d2l_cpu.Adapter.save`` without PyTorch."""
    from safetensors.numpy import load_file

    weights: Weights = {}
    for key, array in load_file(str(path)).items():
        module, part = key.rsplit(".", 1)
        weights.setdefault(module, {})[part] = array
    return weights


def adapter_rank(weights: Weights) -> int:
    ranks = {int(ab[part].shape[1]) for ab in weights.values() for part in ("A", "B")}
    if len(ranks) != 1:
        raise ValueError(f"adapter mixes ranks {sorted(ranks)}")
    return ranks.pop()


def lora_tensors(weights: Weights, layer_indices: Sequence[int]) -> Iterator[tuple[str, np.ndarray]]:
    """Yield ``(gguf tensor name, float32 array)`` for every layer of every module."""
    for module, ab in weights.items():
        if module not in GGUF_WEIGHT:
            raise KeyError(f"no llama.cpp weight name known for module {module!r}")
        a = np.asarray(ab["A"], dtype=np.float32)
        b = np.asarray(ab["B"], dtype=np.float32)
        if a.ndim != 3 or b.ndim != 3 or a.shape[:2] != b.shape[:2]:
            raise ValueError(f"{module}: expected A [layers, r, d_in] and B [layers, r, d_out], got {a.shape} and {b.shape}")
        if a.shape[0] != len(layer_indices):
            raise ValueError(f"{module}: {a.shape[0]} layers of weights for {len(layer_indices)} layer indices")
        for position, layer in enumerate(layer_indices):
            name = GGUF_WEIGHT[module].format(layer=int(layer))
            yield f"{name}.lora_a", np.ascontiguousarray(a[position])
            yield f"{name}.lora_b", np.ascontiguousarray(b[position].T)


def write_gguf_lora(
    path: str | Path,
    weights: Weights,
    *,
    scaling: float,
    layer_indices: Sequence[int],
    arch: str = "gemma2",
    name: str = "potluck adapter",
) -> int:
    """Write ``weights`` as a llama.cpp LoRA adapter and return the file size in bytes.

    ``scaling`` is D2L's multiplier on the update. llama.cpp multiplies by
    ``alpha / rank``, so ``alpha`` is stored as ``scaling * rank``.
    """
    import gguf

    rank = adapter_rank(weights)
    writer = gguf.GGUFWriter(str(path), arch)
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, float(scaling) * rank)
    writer.add_name(name)
    for tensor_name, array in lora_tensors(weights, layer_indices):
        writer.add_tensor(tensor_name, array)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return Path(path).stat().st_size
