"""Checks that the GGUF layout carries exactly D2L's weight update.

These need numpy and gguf only; no model weights.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from potluck.gguf_lora import adapter_rank, lora_tensors, write_gguf_lora  # noqa: E402

LAYERS, RANK, D_IN, D_OUT = 3, 4, 10, 6
SCALING = 45.254833995939045


def _adapter(seed: int) -> dict[str, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    return {
        "down_proj": {
            "A": rng.standard_normal((LAYERS, RANK, D_IN), dtype=np.float32),
            "B": rng.standard_normal((LAYERS, RANK, D_OUT), dtype=np.float32),
        }
    }


def _llama_update(tensors: dict[str, np.ndarray], layer: int, x: np.ndarray, alpha: float) -> np.ndarray:
    """What llama.cpp adds to ``W x`` for one adapter at scale 1."""
    a = tensors[f"blk.{layer}.ffn_down.weight.lora_a"]
    b = tensors[f"blk.{layer}.ffn_down.weight.lora_b"]
    return (alpha / b.shape[1]) * (b @ (a @ x))


def test_layout_matches_d2l_update_for_every_layer():
    weights = _adapter(0)
    tensors = dict(lora_tensors(weights, range(LAYERS)))
    assert len(tensors) == 2 * LAYERS
    x = np.random.default_rng(1).standard_normal(D_IN).astype(np.float32)
    for layer in range(LAYERS):
        a, b = weights["down_proj"]["A"][layer], weights["down_proj"]["B"][layer]
        d2l = (x @ a.T) @ b * SCALING  # ctx_to_lora.modeling.lora_layer.lora_forward
        assert tensors[f"blk.{layer}.ffn_down.weight.lora_a"].shape == (RANK, D_IN)
        assert tensors[f"blk.{layer}.ffn_down.weight.lora_b"].shape == (D_OUT, RANK)
        np.testing.assert_allclose(_llama_update(tensors, layer, x, SCALING * RANK), d2l, rtol=1e-4, atol=1e-4)


def test_separate_adapters_sum_to_rank_concatenation():
    first, second = _adapter(2), _adapter(3)
    x = np.random.default_rng(4).standard_normal(D_IN).astype(np.float32)
    summed = sum(_llama_update(dict(lora_tensors(w, range(LAYERS))), 1, x, SCALING * RANK) for w in (first, second))
    # D2L's combine_lora stacks adapters along the rank axis.
    a = np.concatenate([first["down_proj"]["A"][1], second["down_proj"]["A"][1]])
    b = np.concatenate([first["down_proj"]["B"][1], second["down_proj"]["B"][1]])
    np.testing.assert_allclose(summed, (x @ a.T) @ b * SCALING, rtol=1e-4, atol=1e-3)


def test_layer_indices_choose_the_block_names():
    names = [name for name, _ in lora_tensors(_adapter(5), [4, 7, 9])]
    assert names[0] == "blk.4.ffn_down.weight.lora_a"
    assert names[-1] == "blk.9.ffn_down.weight.lora_b"


def test_wrong_layer_count_and_unknown_module_are_rejected():
    with pytest.raises(ValueError):
        list(lora_tensors(_adapter(6), range(LAYERS + 1)))
    with pytest.raises(KeyError):
        list(lora_tensors({"mystery_proj": _adapter(6)["down_proj"]}, range(LAYERS)))


def test_written_file_reads_back_as_a_lora_adapter(tmp_path):
    gguf = pytest.importorskip("gguf")
    weights = _adapter(7)
    path = tmp_path / "adapter.gguf"
    size = write_gguf_lora(path, weights, scaling=SCALING, layer_indices=range(LAYERS))
    assert size == path.stat().st_size

    reader = gguf.GGUFReader(str(path))
    fields = {key: field.contents() for key, field in reader.fields.items() if not key.startswith("GGUF.")}
    assert fields["general.type"] == "adapter"
    assert fields["general.architecture"] == "gemma2"
    assert fields["adapter.type"] == "lora"
    assert fields["adapter.lora.alpha"] == pytest.approx(SCALING * adapter_rank(weights))

    stored = {t.name: np.array(t.data).reshape([int(d) for d in reversed(t.shape)]) for t in reader.tensors}
    np.testing.assert_array_equal(stored["blk.2.ffn_down.weight.lora_a"], weights["down_proj"]["A"][2])
    np.testing.assert_array_equal(stored["blk.2.ffn_down.weight.lora_b"], weights["down_proj"]["B"][2].T)
