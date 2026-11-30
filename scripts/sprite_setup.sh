#!/usr/bin/env bash
# Prepare a fresh Fly.io Sprite for Potluck: PyTorch for baking on nodes,
# llama.cpp for answering on the hub.
#
# Run inside the Sprite:
#   sprite exec -s <sprite> --no-stdin --file scripts/sprite_setup.sh:/tmp/sprite_setup.sh -- env ROLE=node bash /tmp/sprite_setup.sh
#
# ROLE=node  D2L, the hypernetwork checkpoint and Gemma in PyTorch (bakes adapters)
# ROLE=hub   llama.cpp and Gemma quantised to 8-bit GGUF (answers questions)
# ROLE=all   both, for a single-Sprite proof
#
# Upstream D2L's install.sh pins a CUDA torch build, flash-attn and bitsandbytes.
# None of those exist for a GPU-less machine, so this installs the CPU wheel
# and only the libraries the inference path imports.
set -euo pipefail

ROLE="${ROLE:-all}"
D2L_REV="${D2L_REV:-baa85db4d5df9b29d618af432d6ebf28b3ad5a29}"
# Same weights as google/gemma-2-2b-it. Set BASE_MODEL_REPO=google/gemma-2-2b-it
# once the Hugging Face connector (or HF_TOKEN) grants access to the gated repo.
BASE_MODEL_REPO="${BASE_MODEL_REPO:-unsloth/gemma-2-2b-it}"
# gemma_2b_d2l is the multi-chunk checkpoint; adapters from it stay correct when merged.
CHECKPOINTS="${CHECKPOINTS:-gemma_2b_d2l}"
# llama.cpp release: prebuilt CPU server for the hub, gguf writer for the nodes.
LLAMA_TAG="${LLAMA_TAG:-b12844}"

export HF_HUB_ENABLE_HF_TRANSFER=1 HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DISABLE_TELEMETRY=1
MODEL_DIR="$HOME/models/gemma-2-2b-it"
GGUF="$HOME/models/gemma-2-2b-it-Q8_0.gguf"

# llama.cpp source: both roles need its gguf-py package, the hub also its converter.
mkdir -p "$HOME/llama" "$HOME/models"
cd "$HOME/llama"
[ -d src ] || git clone -q --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp src 2>/dev/null

if [ "$ROLE" = node ] || [ "$ROLE" = all ]; then
  cd "$HOME"
  [ -d doc-to-lora ] || git clone -q https://github.com/SakanaAI/doc-to-lora
  cd doc-to-lora
  git checkout -q "$D2L_REV"

  [ -d .venv ] || uv venv --python 3.10 -q
  uv pip install -q --python .venv/bin/python torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
  uv pip install -q --python .venv/bin/python \
    transformers==4.51.3 tokenizers==0.21.0 peft==0.15.2 accelerate==1.6.0 \
    einops==0.8.1 jaxtyping==0.3.2 datasets==3.6.0 numpy==2.2.6 pyyaml \
    safetensors==0.5.3 "huggingface_hub[hf_transfer]==0.35.3" pytest
  uv pip install -q --python .venv/bin/python --no-deps -e .
  # Baking writes adapters as GGUF.
  uv pip install -q --python .venv/bin/python "$HOME/llama/src/gguf-py"

  for name in $CHECKPOINTS; do
    .venv/bin/huggingface-cli download SakanaAI/doc-to-lora --local-dir trained_d2l --include "$name/*" >/dev/null
  done
  .venv/bin/huggingface-cli download "$BASE_MODEL_REPO" --local-dir "$MODEL_DIR" --exclude "*.gguf" >/dev/null

  .venv/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'threads', torch.get_num_threads())"
  du -sh trained_d2l "$MODEL_DIR"
fi

if [ "$ROLE" = hub ] || [ "$ROLE" = all ]; then
  cd "$HOME/llama"
  if [ ! -x "llama-$LLAMA_TAG/llama-server" ]; then
    curl -sLO "https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_TAG/llama-$LLAMA_TAG-bin-ubuntu-x64.tar.gz"
    tar xzf "llama-$LLAMA_TAG-bin-ubuntu-x64.tar.gz"
  fi

  # Quantise Gemma to 8-bit GGUF once (2.78 GB). The converter wants newer torch
  # and transformers than D2L does, so it gets its own environment.
  if [ ! -f "$GGUF" ]; then
    [ -d venv ] || uv venv --python 3.12 -q venv
    uv pip install -q --python venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
    uv pip install -q --python venv/bin/python "numpy~=2.2.6" "sentencepiece>=0.1.98,<0.3.0" \
      "transformers==4.57.6" "protobuf>=4.21.0,<5.0.0" safetensors \
      "huggingface_hub[hf_transfer]" ./src/gguf-py
    [ -f "$MODEL_DIR/model.safetensors" ] || \
      venv/bin/hf download "$BASE_MODEL_REPO" --local-dir "$MODEL_DIR" --exclude "*.gguf" >/dev/null
    venv/bin/python src/convert_hf_to_gguf.py "$MODEL_DIR" --outfile "$GGUF" --outtype q8_0 >/dev/null 2>&1
  fi
  # The hub service itself: standard library plus the Anthropic SDK for the host agent.
  [ -x "$HOME/potluck-venv/bin/python" ] || uv venv --python 3.13 -q "$HOME/potluck-venv"
  uv pip install -q --python "$HOME/potluck-venv/bin/python" "anthropic==2.14.0"

  "llama-$LLAMA_TAG/llama-server" --version 2>&1 | head -1
  ls -la "$GGUF"
fi
