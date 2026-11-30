# Potluck

**An AI coordinator agent that reads weights instead of documents.**

[Demo](https://potluck-hub-ja43.sprites.app) · [Architecture](docs/architecture.md) · [Measurements](docs/measurements.md) · [Run it](docs/running.md) · [Limits](docs/limits.md)

![The Potluck page after a plan: the food the plan settled on sits on the table, and the schedule is drawn as a calendar below it](docs/potluck.png)

Potluck plans a family Thanksgiving on four [Fly.io Sprites](https://sprites.dev), with no GPU.

1. Each household's Sprite keeps its own note: flights, guests, allergies, dishes. The note never leaves it.
2. [Doc-to-LoRA](https://github.com/SakanaAI/doc-to-lora) bakes every line into a LoRA adapter in about 1.5 s on a CPU. Only the adapters go to the hub, over Fly's private network.
3. On the hub, Claude asks Gemma-2-2b short questions with one line's adapter switched on at a time, then writes the plan.
4. When a note changes, that line is rebaked and the agent plans again.

## The demo

Maya's family drives up a day early, Sam's flies in with a baby, and Aunt Delphine hosts with her car in the shop ([`notes/`](notes)). Each note line is a covered dish: Gemma tastes them as Claude asks, and the finished plan leaves the food on the table and a calendar below. With the adapters Gemma answers 9 of 9 questions about the notes; without them, none. The demo replays a recorded run; with the deployment key the page drives the live fleet.

## How it fits together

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

- The household node (`potluck/node.py`) bakes each new note line into its own adapter and uploads only what the hub lacks.
- The hub (`potluck/hub.py`) serves Gemma with every adapter loaded; each question switches on one household's lines. It never holds note text.
- The host agent (`potluck/host.py`) is Claude with one tool, `ask_household`. It reads each line, double-checks what the plan leans on, and after an edit rereads only what changed.
- [Sprites Fly6PN](https://github.com/symkat/sprites-fly6pn) joins the Sprites to Fly's private network, and Sprites connectors hold the Claude and Fly API keys, so no Sprite does.

Built for Fly.io Hacksgiving 2026 with [Doc-to-LoRA](https://github.com/SakanaAI/doc-to-lora), [llama.cpp](https://github.com/ggml-org/llama.cpp), Gemma-2-2b-it and Claude.
