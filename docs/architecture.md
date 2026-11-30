# Architecture

```
 household Sprite (x3)                     hub Sprite
 ┌────────────────────────────┐            ┌─────────────────────────────────┐
 │ note.txt   (never leaves)  │            │ llama.cpp, Gemma-2-2b Q8         │
 │   │ agent loop watches it  │  adapters  │   + one LoRA file per note line  │
 │   ▼                        │  9.6 MB    │ each question switches on a few  │
 │ Doc-to-LoRA hypernetwork   │  per line  │ lines of one household, rest off │
 │ (PyTorch, CPU, one line    │ ─────────▶ │                                  │
 │  at a time)                │  Fly 6PN   │ host agent ── Sprites connector ─┼──▶ Claude
 └────────────────────────────┘ (WireGuard)│ asks questions, sees answers     │
                                           └─────────────────────────────────┘
```

## Household node (`potluck/node.py`)

An agent loop: observe the note, and when its text changes, bake the lines that are new and publish. Each line is baked on its own into one adapter file (a "chunk"), named by a hash of the line. The node tells the hub which chunks make up the note and uploads only the files the hub lacks, so a one-line change costs one bake and one 9.6 MB upload. What leaves the node is adapter files, their ids, a version number, timings and a 12-character hash of the note.

## One adapter per line

A node holds the hypernetwork and Gemma in 6.5 GB of an 8 GB Sprite, and baking a 140-token note in one pass ran a Sprite out of memory until it restarted; lines of up to 42 tokens bake in 1.3 to 2.3 s. The D2L checkpoint was also trained on notes split into one to eight chunks whose adapters are added together, which is exactly what the hub does with a household's lines. So a note is at most eight lines of at most 44 tokens, and each line should state one fact: a line that held two read back with one of them missing.

## Doc-to-LoRA on a CPU (`potluck/d2l_cpu.py`)

Upstream D2L assumes a CUDA GPU in four places: device placement, a 4-bit bitsandbytes copy of the model as context encoder, flash-attn inside the perceiver, and a CUDA autocast block. This module keeps D2L's hypernetwork, weights and LoRA math untouched and replaces only that glue: one bfloat16 Gemma, float32 arithmetic through reusable scratch buffers, and a plain attention loop in place of flash-attn.

## Adapters as llama.cpp LoRA files (`potluck/gguf_lora.py`)

D2L applies `out + (x @ A.T) @ B * scaling`; llama.cpp applies `out + (alpha / r) * lora_b @ lora_a @ x`. So `lora_a = A`, `lora_b = B.T`, `alpha = scaling * r`, and the numbers D2L generated are written unchanged. Converting one adapter takes about 10 ms.

## Hub (`potluck/hub.py`, `potluck/llama_serve.py`)

One `llama-server` holds 8-bit Gemma and every line adapter of every household. llama.cpp adds each loaded adapter to the same weight with its own scale, which is D2L's way of merging chunks. So merging happens in each request, which lists a scale per adapter: asking one household means its lines at 1 and everything else at 0. The hub never holds note text.

## Routing (`potluck/route.py`)

Recall falls as more line adapters are switched on at once (see [measurements](measurements.md)). So before a question for one household is answered, the hub asks that household's Sprite which lines the question is about. The Sprite compares the question's words with the lines of its note, counting rare words for more and ignoring any word found in more than half the lines, and returns the ids of at most three chunks, never text. The hub answers with only those chunks on. When no telling word matches, or the Sprite does not reply within 4 seconds, all of the household's lines are used.

## Host agent (`potluck/host.py`)

Claude (`claude-opus-5-5`, official Anthropic SDK) with one tool, `ask_household(household, line, question)`. It starts from a menu: for every note line, the hub asks Gemma, with only that line's adapter on, what the text is about, and keeps the answer as a rough label. Claude reads each line it needs with "What does the text say?", confirms the facts the plan leans on with a second, specific question to the same line, works out the dependencies between households, and writes the plan. It sees labels, its own questions and Gemma's answers, never a note. When a household's adapters change, the hub works out which lines are new and starts the agent again with every earlier answer that still holds, so it reads only the changed lines again. Requests opt in to the API's refusal fallback.

## Keys stay in connectors

No Sprite holds an API key. Claude is called at the Sprites connector gateway with a placeholder key; the gateway recognises the calling Sprite and adds the real one. The private mesh uses a second connector the same way, for the Fly API.

## Private mesh (`scripts/deploy.sh mesh`)

Sprites have no private network of their own, and their URLs need a login. [Sprites Fly6PN](https://github.com/symkat/sprites-fly6pn) joins each Sprite to the Fly organization's private network (6PN) as a WireGuard peer named `sprite-<sprite>._peer.internal`. A node reaches the hub at `http://sprite-potluck-hub._peer.internal:8080`. No machine outside the fleet carries an adapter, and nothing is exposed to the internet.

## Credits

- [Doc-to-LoRA](https://github.com/SakanaAI/doc-to-lora) by Sakana AI (MIT): hypernetwork code and the `gemma_2b_d2l` checkpoint.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), release `b12844`.
- [Sprites Fly6PN](https://github.com/symkat/sprites-fly6pn) by symkat: joins a Sprite to the Fly private network.
- Claude by Anthropic, through the official Python SDK.
- Gemma-2-2b-it by Google.
