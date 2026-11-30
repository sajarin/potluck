"""CPU-only runtime for Sakana AI's Doc-to-LoRA (D2L).

Upstream D2L assumes a CUDA GPU in four places:

1. the base model and the context encoder are loaded with ``device="cuda"``;
2. the context encoder is a second, 4-bit (bitsandbytes) copy of the base model;
3. the perceiver hypernetwork calls flash-attn (``flash_attn_varlen_func``);
4. the hypernetwork forward runs under ``torch.autocast("cuda")``.

This module keeps D2L's hypernetwork, weights and LoRA math untouched and
replaces only that glue, so the whole pipeline fits on a GPU-less 8 GB machine:

* one copy of Gemma is held in bfloat16 (about 5.2 GB) and shared between the
  context encoder and the generator;
* linear layers upcast their weight into a reusable float32 scratch buffer per
  call, so arithmetic is plain float32 BLAS rather than slow bf16 kernels;
* flash-attn's variable-length attention is replaced by an equivalent
  ``scaled_dot_product_attention`` loop;
* the vocabulary projection is computed in row chunks so the 590M-parameter
  embedding matrix is never materialised in float32;
* weights are copied into anonymous memory, because memory-mapped weights
  larger than the page cache thrash the disk on a small VM.
"""

from __future__ import annotations

import gc
import resource
import sys
import time
import types
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

GEMMA_CHAT_TEMPLATE = "chat_templates/google/gemma-2-2b-it.jinja"
VOCAB_CHUNK_ROWS = 16_000


# --------------------------------------------------------------------------- #
# flash-attn replacements
# --------------------------------------------------------------------------- #


def _unpad_input(hidden_states: Tensor, attention_mask: Tensor, unused_mask=None):
    """CPU equivalent of ``flash_attn.bert_padding.unpad_input`` (5-tuple form)."""
    seqlens = attention_mask.sum(dim=-1, dtype=torch.int32)
    indices = torch.nonzero(attention_mask.flatten(), as_tuple=False).flatten()
    cu_seqlens = F.pad(torch.cumsum(seqlens, dim=0, dtype=torch.int32), (1, 0))
    flat = hidden_states.reshape(-1, *hidden_states.shape[2:])
    return flat[indices], indices, cu_seqlens, int(seqlens.max()), seqlens


def _varlen_attention(
    query_states: Tensor,
    key_states: Tensor,
    value_states: Tensor,
    attention_mask,
    query_length,
    is_causal: bool = False,
    dropout: float = 0.0,
    position_ids=None,
    cu_seq_lens_q: Tensor | None = None,
    cu_seq_lens_k: Tensor | None = None,
    **_unused,
) -> Tensor:
    """CPU equivalent of the variable-length branch of ``_flash_attention_forward``.

    Sequence ``i`` owns queries ``[cu_q[i], cu_q[i+1])`` and keys
    ``[cu_k[i], cu_k[i+1])`` of the flattened ``[tokens, heads, head_dim]`` inputs.
    """
    if attention_mask is not None or is_causal:
        raise NotImplementedError("only the non-causal varlen path is ported")
    if cu_seq_lens_q is None or cu_seq_lens_k is None:
        raise NotImplementedError("cu_seq_lens are required on CPU")
    batch = query_states.size(0)
    heads, head_dim = query_states.shape[-2:]
    q = query_states.reshape(-1, heads, head_dim)
    k = key_states.reshape(-1, heads, head_dim)
    v = value_states.reshape(-1, heads, head_dim)
    cu_q = cu_seq_lens_q.tolist()
    cu_k = cu_seq_lens_k.tolist()
    outs = []
    for i in range(len(cu_q) - 1):
        qi = q[cu_q[i] : cu_q[i + 1]].transpose(0, 1)
        ki = k[cu_k[i] : cu_k[i + 1]].transpose(0, 1)
        vi = v[cu_k[i] : cu_k[i + 1]].transpose(0, 1)
        outs.append(F.scaled_dot_product_attention(qi, ki, vi).transpose(0, 1))
    return torch.cat(outs, dim=0).view(batch, -1, heads, head_dim)


def install_cpu_shims() -> None:
    """Let D2L's perceiver build and run without flash-attn or CUDA."""
    import ctx_to_lora.modeling.idefics2 as idefics2

    idefics2.unpad_input = _unpad_input
    idefics2._flash_attention_forward = _varlen_attention
    # transformers refuses "flash_attention_2" without the package; the class
    # name is only a dispatch key here, the math is _varlen_attention above.
    idefics2.Idefics2PreTrainedModel._check_and_enable_flash_attn_2 = classmethod(
        lambda cls, config, *args, **kwargs: config
    )


# --------------------------------------------------------------------------- #
# bf16 storage, float32 arithmetic
# --------------------------------------------------------------------------- #


class _Scratch:
    """One reusable float32 buffer per weight shape (about 220 MB for Gemma-2-2b)."""

    def __init__(self) -> None:
        self._buffers: dict[tuple[int, ...], Tensor] = {}

    def upcast(self, weight: Tensor) -> Tensor:
        buf = self._buffers.get(tuple(weight.shape))
        if buf is None:
            buf = torch.empty(weight.shape, dtype=torch.float32)
            self._buffers[tuple(weight.shape)] = buf
        buf.copy_(weight)
        return buf


def _own_memory(model: nn.Module) -> None:
    """Replace memory-mapped parameters with private copies, one at a time."""
    for param in model.parameters():
        param.data = param.data.clone()
    gc.collect()


def log(message: str) -> None:
    print(f"[d2l-cpu {time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)


def _make_float32_compute(model: nn.Module) -> None:
    """Keep big matrices in bf16 but make every activation float32."""
    scratch = _Scratch()

    def linear_forward(self, x):
        bias = None if self.bias is None else self.bias.float()
        return F.linear(x.float(), scratch.upcast(self.weight), bias)

    def embedding_forward(self, ids):
        return F.embedding(ids, self.weight).float()

    for module in model.modules():
        if isinstance(module, nn.Linear):
            module.forward = types.MethodType(linear_forward, module)
        elif isinstance(module, nn.Embedding):
            module.forward = types.MethodType(embedding_forward, module)
        elif type(module).__name__.endswith("RMSNorm"):
            module.float()


# --------------------------------------------------------------------------- #
# adapters
# --------------------------------------------------------------------------- #


@dataclass
class Adapter:
    """What one node shares: per-layer LoRA factors for one document.

    ``weights[module]["A"]`` is ``[n_layers, r, d_in]`` and ``["B"]`` is
    ``[n_layers, r, d_out]``; the weight update is ``scaling * B^T A``.
    """

    weights: dict[str, dict[str, Tensor]]

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for m in self.weights.values() for t in m.values())

    def save(self, path: str | Path) -> None:
        from safetensors.torch import save_file

        flat = {f"{m}.{k}": t.contiguous() for m, ab in self.weights.items() for k, t in ab.items()}
        save_file(flat, str(path))

    @classmethod
    def load(cls, path: str | Path) -> "Adapter":
        from safetensors.torch import load_file

        weights: dict[str, dict[str, Tensor]] = {}
        for key, tensor in load_file(str(path)).items():
            module, part = key.rsplit(".", 1)
            weights.setdefault(module, {})[part] = tensor
        return cls(weights)


@dataclass
class Timings:
    seconds: dict[str, float] = field(default_factory=dict)

    @contextmanager
    def measure(self, name: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[name] = round(time.perf_counter() - start, 3)


def peak_rss_gb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss / (1024**3 if sys.platform == "darwin" else 1024**2), 2)


# --------------------------------------------------------------------------- #
# runtime
# --------------------------------------------------------------------------- #


class D2LCpu:
    """Doc-to-LoRA on CPU: bake a note into an adapter, merge adapters, answer."""

    def __init__(self, checkpoint: str | Path, base_model: str | Path, d2l_repo: str | Path):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.timings = Timings()
        install_cpu_shims()
        from ctx_to_lora.modeling.hypernet import HyperLoRA
        from ctx_to_lora.modeling.lora_merger import combine_lora

        self._combine_lora = combine_lora

        # The hypernetwork goes first: its load briefly needs twice its size.
        with self.timings.measure("load_hypernet"):
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            self.trained_base_name = state.pop("base_model_name_or_path")
            self.hypernet_config = state.pop("hypernet_config")
            self.ctx_encoder_args = state.pop("ctx_encoder_args")
            state = {k.removeprefix("_orig_mod."): v.float() for k, v in state.items()}
            self.hypernet = HyperLoRA(self.hypernet_config).eval()
            self.hypernet.load_state_dict(state, strict=True, assign=True)
            del state
            gc.collect()
            for p in self.hypernet.parameters():
                p.requires_grad_(False)
            self.scaling = float(self.hypernet_config.lora_config.lora_alpha)
            self.layer_indices = [int(i) for i in self.hypernet.layer_indices]
            self.target_modules = tuple(self.hypernet.target_modules)
            self.rank = int(self.hypernet.r)
            # The learned bias adapter is shared by every merge; keep a copy so
            # the hypernetwork itself can be released after baking.
            self.head_bias = (
                {m: {k: t.detach().clone() for k, t in ab.items()} for m, ab in self.hypernet.get_head_bias().items()}
                if self.hypernet.config.use_bias
                else None
            )
        log(f"hypernet loaded in {self.timings.seconds['load_hypernet']}s, peak rss {peak_rss_gb()} GB")

        with self.timings.measure("load_gemma"):
            self.tokenizer = AutoTokenizer.from_pretrained(
                str(base_model), padding_side="left", truncation_side="left"
            )
            template = (Path(d2l_repo) / GEMMA_CHAT_TEMPLATE).read_text()
            # Same normalisation as ctx_to_lora.model_loading.get_tokenizer.
            self.tokenizer.chat_template = template.replace("    ", "").replace("\n", "")
            lm = AutoModelForCausalLM.from_pretrained(
                str(base_model),
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                attn_implementation="eager",
            ).eval()
            for p in lm.parameters():
                p.requires_grad_(False)
            self.config = lm.config
            self.gemma = lm.model  # shared by the context encoder and the generator
            self.vocab = self.gemma.embed_tokens.weight  # tied output embedding, bf16
            del lm
            _own_memory(self.gemma)
            _make_float32_compute(self.gemma)
            self._active: dict[str, dict[str, Tensor]] | None = None
            self._vocab_scratch = torch.empty((VOCAB_CHUNK_ROWS, self.vocab.shape[1]), dtype=torch.float32)
            self._patch_lora_targets()
        log(f"gemma loaded in {self.timings.seconds['load_gemma']}s, peak rss {peak_rss_gb()} GB")

        self.stop_ids = {
            self.tokenizer.eos_token_id,
            self.tokenizer.convert_tokens_to_ids("<end_of_turn>"),
        }

    # -- LoRA application ---------------------------------------------------- #

    def _patch_lora_targets(self) -> None:
        runtime = self
        for layer_idx in self.layer_indices:
            mlp = self.gemma.layers[layer_idx].mlp
            for name in self.target_modules:
                module = getattr(mlp, name)
                base_forward = module.forward

                def forward(x, _base=base_forward, _name=name, _layer=layer_idx):
                    out = _base(x)
                    active = runtime._active
                    if active is None:
                        return out
                    a = active[_name]["A"][_layer]
                    b = active[_name]["B"][_layer]
                    # Same update as ctx_to_lora.modeling.lora_layer.lora_forward.
                    return out + (x.float() @ a.T) @ b * runtime.scaling

                module.forward = forward

    def release_hypernet(self) -> None:
        """Free the hypernetwork (about 1.3 GB) once every note is baked."""
        self.hypernet = None
        gc.collect()

    # -- bake ---------------------------------------------------------------- #

    def _ctx_ids(self, note: str) -> Tensor:
        # Mirrors ctx_to_lora.data.processing.tokenize_ctx_text.
        ids = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": ""}, {"role": "user", "content": note.strip()}],
            tokenize=True,
            add_generation_prompt=True,
            add_special_tokens=False,
        )
        return torch.tensor([ids])

    @torch.inference_mode()
    def bake(self, note: str) -> Adapter:
        """Turn a private note into a LoRA adapter with one hypernetwork pass."""
        if self.hypernet is None:
            raise RuntimeError("hypernetwork was released; baking needs it loaded")
        ctx_ids = self._ctx_ids(note)
        mask = torch.ones_like(ctx_ids)
        previous, self._active = self._active, None
        layers = self.gemma.layers
        self.gemma.layers = layers[:-1]  # PerLayerActivations drops the last block
        try:
            out = self.gemma(
                input_ids=ctx_ids, attention_mask=mask, output_hidden_states=True, use_cache=False
            )
        finally:
            self.gemma.layers = layers
            self._active = previous
        features = torch.stack(out.hidden_states, dim=1).float()
        loras, _ = self.hypernet.generate_weights(features, mask, None)
        return Adapter({m: {k: t[0].clone() for k, t in ab.items()} for m, ab in loras.items()})

    # -- merge --------------------------------------------------------------- #

    def merge(self, adapters: list[Adapter]) -> dict[str, dict[str, Tensor]] | None:
        """Concatenate adapters along rank with D2L's own ``combine_lora``.

        Rank concatenation equals summing the weight updates, so removing one
        adapter from the list removes exactly that node's contribution.
        """
        if not adapters:
            return None
        stacked = {
            m: {k: torch.stack([a.weights[m][k].float() for a in adapters]) for k in ("A", "B")}
            for m in adapters[0].weights
        }
        combined = self._combine_lora(stacked, torch.tensor([len(adapters)]), lora_bias=self.head_bias)
        return {m: {k: t[0].contiguous() for k, t in ab.items()} for m, ab in combined.items()}

    # -- answer -------------------------------------------------------------- #

    def _next_token(self, hidden: Tensor) -> int:
        best_value, best_id = float("-inf"), -1
        for start in range(0, self.vocab.shape[0], VOCAB_CHUNK_ROWS):
            rows = self.vocab[start : start + VOCAB_CHUNK_ROWS]
            chunk = self._vocab_scratch[: rows.shape[0]]
            chunk.copy_(rows)
            logits = chunk @ hidden
            value, index = logits.max(dim=0)
            if value.item() > best_value:
                best_value, best_id = value.item(), start + int(index)
        return best_id

    @torch.inference_mode()
    def answer(self, question: str, adapters: list[Adapter] | None = None, max_new_tokens: int = 32) -> str:
        """Greedy answer with zero context tokens; knowledge comes only from adapters."""
        from transformers import DynamicCache

        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=True,
            add_generation_prompt=True,
            add_special_tokens=False,
        )
        self._active = self.merge(adapters or [])
        try:
            cache = DynamicCache()
            step_ids = torch.tensor([prompt])
            seen = len(prompt)
            generated: list[int] = []
            for _ in range(max_new_tokens):
                out = self.gemma(
                    input_ids=step_ids,
                    attention_mask=torch.ones(1, seen, dtype=torch.long),
                    past_key_values=cache,
                    use_cache=True,
                )
                cache = out.past_key_values
                token = self._next_token(out.last_hidden_state[0, -1])
                if token in self.stop_ids:
                    break
                generated.append(token)
                step_ids = torch.tensor([[token]])
                seen += 1
        finally:
            self._active = None
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()
