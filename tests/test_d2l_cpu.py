"""Checks for the flash-attn replacements and float32 scratch buffers.

These need only torch, so they run in seconds without any model weights.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from potluck.d2l_cpu import _Scratch, _unpad_input, _varlen_attention  # noqa: E402


def test_unpad_input_drops_padding_and_reports_boundaries():
    hidden = torch.arange(2 * 3 * 2, dtype=torch.float32).reshape(2, 3, 2)
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    flat, indices, cu_seqlens, max_len, seqlens = _unpad_input(hidden, mask)
    assert flat.shape == (5, 2)
    assert indices.tolist() == [0, 1, 3, 4, 5]
    assert cu_seqlens.tolist() == [0, 2, 5]
    assert max_len == 3
    assert seqlens.tolist() == [2, 3]
    assert torch.equal(flat[2], hidden[1, 0])


def _reference_attention(q, k, v):
    # q: [Lq, H, D], k/v: [Lk, H, D]
    scores = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(q.shape[-1])
    return torch.einsum("hqk,khd->qhd", scores.softmax(dim=-1), v)


def test_varlen_attention_matches_per_sequence_reference():
    torch.manual_seed(0)
    heads, dim, n_latents = 4, 8, 3
    key_lens = [5, 2, 7]
    batch = len(key_lens)
    q = torch.randn(batch, n_latents, heads, dim)
    k = torch.randn(1, sum(key_lens), heads, dim)
    v = torch.randn(1, sum(key_lens), heads, dim)
    cu_q = torch.arange(batch + 1, dtype=torch.int32) * n_latents
    cu_k = torch.tensor([0, 5, 7, 14], dtype=torch.int32)

    out = _varlen_attention(
        q, k, v, None, n_latents, is_causal=False, position_ids=True, cu_seq_lens_q=cu_q, cu_seq_lens_k=cu_k
    )

    assert out.shape == (batch, n_latents, heads, dim)
    for i in range(batch):
        expected = _reference_attention(q[i], k[0, cu_k[i] : cu_k[i + 1]], v[0, cu_k[i] : cu_k[i + 1]])
        assert torch.allclose(out[i], expected, atol=1e-5)


def test_varlen_attention_isolates_sequences():
    torch.manual_seed(1)
    heads, dim = 2, 4
    q = torch.randn(2, 3, heads, dim)
    k = torch.randn(1, 6, heads, dim)
    v = torch.randn(1, 6, heads, dim)
    cu_q = torch.tensor([0, 3, 6], dtype=torch.int32)
    cu_k = torch.tensor([0, 2, 6], dtype=torch.int32)
    kwargs = dict(is_causal=False, position_ids=True, cu_seq_lens_q=cu_q, cu_seq_lens_k=cu_k)

    before = _varlen_attention(q, k, v, None, 3, **kwargs)
    k2, v2 = k.clone(), v.clone()
    k2[0, 2:] += 10.0
    v2[0, 2:] -= 10.0
    after = _varlen_attention(q, k2, v2, None, 3, **kwargs)

    assert torch.allclose(before[0], after[0])
    assert not torch.allclose(before[1], after[1])


def test_scratch_upcast_equals_float_cast_and_reuses_buffer():
    scratch = _Scratch()
    first = torch.randn(6, 5).to(torch.bfloat16)
    second = torch.randn(6, 5).to(torch.bfloat16)
    a = scratch.upcast(first)
    assert a.dtype == torch.float32
    assert torch.equal(a, first.float())
    b = scratch.upcast(second)
    assert b is a
    assert torch.equal(b, second.float())
