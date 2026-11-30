# Potluck

An AI coordinator agent that reads weights, not documents.

![The Potluck page after a plan: the food the plan settled on sits on the table, and the schedule is drawn as a calendar below it](docs/potluck.png)

Potluck is a family Thanksgiving coordinator that runs on four [Fly.io Sprites](https://sprites.dev) with no GPU. Each household's Sprite keeps its own notes: flights, who is coming, allergies, what they are cooking. The notes never leave it. The Sprite bakes each line into a LoRA adapter with Sakana AI's [Doc-to-LoRA](https://github.com/SakanaAI/doc-to-lora) hypernetwork, in about 1.5 seconds on a CPU, and sends only the adapters to a hub Sprite over the Fly private network. On the hub, a coordinator agent (Claude, reached through a Sprites connector) plans the gathering by putting short questions to a small local model with one note line's adapter switched on at a time. When a note changes, that household rebakes the changed line and the agent plans again by itself.

Built for Fly.io Hacksgiving 2026. Demo: https://potluck-hub-ja43.sprites.app, served by the hub Sprite. Opened without the deployment key, the page replays a recorded run of the live fleet in the browser (`results/coordinator-haiku.json`); with the key it drives the live fleet.

## The demo

Three households, three Sprites, three private notes (`notes/`): Maya's family is driving up a day early to help cook, Sam's family is flying in with a baby, and Aunt Delphine is hosting with a car in the shop.

The page draws this as a potluck. Every line adapter is a covered dish on one table, grouped by household. Gemma sits at the table and tastes one dish at a time; Claude, the host, stands beside it with a clipboard. While the agent works, the dish it is asking about lifts its lid, and the question and Gemma's answer appear as speech bubbles. When the plan is done the covered dishes clear away and the food it settled on is left on the table, each with a small flag; click one to read its line. Under the table the schedule is drawn as a calendar, one column per day, coloured by household. Each note opens as a column of facts, one per row, editable in place.

1. The scoreboard asks nine questions whose answers exist only in those notes. Plain Gemma gets none. With each household's adapters it answers from weights alone; nothing from a note is in the prompt.
2. Press Plan. The hub first asks each line adapter what it is about, which gives the agent a menu of rough labels. The agent's questions and the adapters' answers appear as they happen, then the plan: who picks up whom and why, the errands in order, Thursday's oven schedule, the dishes someone cannot eat, and what it could not establish.
3. Edit one line on Sam's Sprite (the flight now lands at 9:15 pm) and press Bake. One line is rebaked, the hub reloads, and the agent replans without being asked, starting with what changed.
4. Switch a household off and its questions go back to wrong answers: the hub stops using its adapters.

## Architecture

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

### Household node (`potluck/node.py`)

An agent loop: observe the note, and when its text changes, bake the lines that are new and publish. Each line is baked on its own into one adapter file (a "chunk"), named by a hash of the line. The node tells the hub which chunks make up the note and uploads only the files the hub lacks, so a one-line change costs one bake and one 9.6 MB upload. What leaves the node is adapter files, their ids, a version number, timings and a 12-character hash of the note.

### One adapter per line

A node holds the hypernetwork and Gemma in 6.5 GB of an 8 GB Sprite, and baking a 140-token note in one pass ran a Sprite out of memory until it restarted; lines of up to 42 tokens bake in 1.3 to 2.3 s. The D2L checkpoint was also trained on notes split into one to eight chunks whose adapters are added together, which is exactly what the hub does with a household's lines. So a note is at most eight lines of at most 44 tokens, and each line should state one fact: a line that held two read back with one of them missing.

### Doc-to-LoRA on a CPU (`potluck/d2l_cpu.py`)

Upstream D2L assumes a CUDA GPU in four places: device placement, a 4-bit bitsandbytes copy of the model as context encoder, flash-attn inside the perceiver, and a CUDA autocast block. This module keeps D2L's hypernetwork, weights and LoRA math untouched and replaces only that glue: one bfloat16 Gemma, float32 arithmetic through reusable scratch buffers, and a plain attention loop in place of flash-attn.

### Adapters as llama.cpp LoRA files (`potluck/gguf_lora.py`)

D2L applies `out + (x @ A.T) @ B * scaling`; llama.cpp applies `out + (alpha / r) * lora_b @ lora_a @ x`. So `lora_a = A`, `lora_b = B.T`, `alpha = scaling * r`, and the numbers D2L generated are written unchanged. Converting one adapter takes about 10 ms.

### Hub (`potluck/hub.py`, `potluck/llama_serve.py`)

One `llama-server` holds 8-bit Gemma and every line adapter of every household. llama.cpp adds each loaded adapter to the same weight with its own scale, which is D2L's way of merging chunks. So merging happens in each request, which lists a scale per adapter: asking one household means its lines at 1 and everything else at 0. The hub never holds note text.

### Routing (`potluck/route.py`)

Recall falls as more line adapters are switched on at once (see Measured). So before a question for one household is answered, the hub asks that household's Sprite which lines the question is about. The Sprite compares the question's words with the lines of its note, counting rare words for more and ignoring any word found in more than half the lines, and returns the ids of at most three chunks, never text. The hub answers with only those chunks on. When no telling word matches, or the Sprite does not reply within 4 seconds, all of the household's lines are used.

### Host agent (`potluck/host.py`)

Claude (`claude-opus-5-5`, official Anthropic SDK) with one tool, `ask_household(household, line, question)`. It starts from a menu: for every note line, the hub asks Gemma, with only that line's adapter on, what the text is about, and keeps the answer as a rough label. Claude reads each line it needs with "What does the text say?", confirms the facts the plan leans on with a second, specific question to the same line, works out the dependencies between households, and writes the plan. It sees labels, its own questions and Gemma's answers, never a note. When a household's adapters change, the hub works out which lines are new and starts the agent again with every earlier answer that still holds, so it reads only the changed lines again. Requests opt in to the API's refusal fallback.

### Keys stay in connectors

No Sprite holds an API key. Claude is called at the Sprites connector gateway with a placeholder key; the gateway recognises the calling Sprite and adds the real one. The private mesh uses a second connector the same way, for the Fly API.

### Private mesh (`scripts/deploy.sh mesh`)

Sprites have no private network of their own, and their URLs need a login. [Sprites Fly6PN](https://github.com/symkat/sprites-fly6pn) joins each Sprite to the Fly organization's private network (6PN) as a WireGuard peer named `sprite-<sprite>._peer.internal`. A node reaches the hub at `http://sprite-potluck-hub._peer.internal:8080`. No machine outside the fleet carries an adapter, and nothing is exposed to the internet.

## Measured

All numbers are from Sprites with 8 vCPU and no GPU, taken on 2026-11-29. Reports are in `results/`.

### Recall

`results/recall.json`: 43 questions about the three notes, graded by substring match.

| Adapters switched on for a question | Correct |
|---|---|
| None (plain Gemma) | 0/43 |
| All 24 lines of all three households | 16/43 |
| All 8 lines of the right household | 32/43 |
| Only the line that states the fact | 41/43 |
| Lines picked by the household's Sprite, live fleet | 42/43 (1.44 lines used on average) |

Recall falls quickly as line adapters are stacked, and the wrong answers are confident mix-ups between lines. That is why a question is answered with one line, or the few lines its household's Sprite picks. The first four rows were measured on one Sprite before three of Delphine's lines were reworded; the last row is the deployed fleet with the notes in `notes/`.

### The plan

`results/coordinator.json`: the live fleet, driven through the HTTP API.

- Scoreboard: 9/9 with adapters, 0/9 plain Gemma, graded in 11.6 s.
- Full plan: 129 s for 48 questions in 3 turns, of which Claude took 60 s. The agent read all 24 lines and confirmed each with a second question. 22 of the 24 readings carried every fact of their line; two dropped the name of the person the line is about, and the plan lists that as unknown instead of guessing.
- The plan it wrote has Maya or Jon collecting the bakery order on Wednesday between 2 and 5 pm because Delphine's car is in the shop, the car seat from Delphine's closet going into the van before the airport run, and Thursday's oven in order: turkey until 2:30 pm, pumpkin pie until 3:15, mac and cheese until 3:40, dinner at 4. It lists the peanut salad against Theo's allergy, the pork stuffing against Sam and Maya, and gluten against Priya.
- Sam's flight changed from 6:40 pm to 9:15 pm: a new plan 27 s after the edit was sent. The agent asked 3 questions, all of Sam's changed line, and the plan opens with "Jon has to do the airport run because Maya doesn't drive after 8 pm". Changing it back: 28 s, 4 questions.
- The same run with `POTLUCK_HOST_MODEL=claude-haiku-5-5` (`results/coordinator-haiku.json`, one run): full plan 120 s for 43 questions in 3 turns, of which Claude took 36 s; flight edit to new plan 24.7 s; changing it back 20.2 s. The plan had the same bakery pickup, car seat and airport run, named Uncle Walt as the guest who needs a sugar-free dessert, and put the mac and cheese in the oven before the pumpkin pie. It was more cautious about the peanut noodle salad ("check the recipe first") and left out how to recognise Sam. The deployed hub runs this model.
- Baking one new line took 2.1 to 2.2 s, three new lines 4.2 s; sending them to the hub took 1.9 to 2.5 s including the llama.cpp restart (1.5 to 1.9 s with 25 adapters loaded). One answer takes about 1.2 s, a line read back about 1.7 s.

### First attempts

The agent's first version asked each household open questions and let the household's Sprite pick the lines. With real adapter answers it used all 48 questions and the plan was wrong (dinner at Maya's house at 1 pm, Maya without a car): a question about something a note does not contain gets a confident invention. Reading one line at a time, from a menu the adapters themselves produce, replaced it. Yes/no questions also failed ("Can Jon drive at night?" was answered no from the line that says he can), so the agent is told not to ask them.

### Sprites pause when idle

A Sprite is frozen when nothing is connected to it. A running service does not prevent that, and traffic from the private network does not wake it. Without a session open on each Sprite, nodes took 10 to 17 minutes to load, a first bake took 8 to 31 minutes, a 9.6 MB upload took between 27 s and several minutes or timed out, and one llama.cpp restart took 113 s. With a session open on each, the same upload took 1.2 s. `scripts/local.sh` therefore holds one session open on every Sprite.

### Earlier slices

One node holds the hypernetwork and Gemma in 6.5 GB and bakes at 6.8 GB; the hub's llama.cpp uses about 3.2 GB with 25 adapters. Answers from llama.cpp run at 11.7 to 17.3 tokens/s, against about 0.9 tokens/s for the same adapters in PyTorch. Adapter file: 9.59 MB per line, rank 8 on `down_proj` of all 26 layers. `results/fleet.json` and `results/mesh.json` are from the earlier three-fact version of the demo.

## Run it

Prerequisites: the `sprite` CLI, logged in, and the two connectors described below.

```bash
# 1. Create Sprites and install each role (about 5 minutes each, in parallel).
for n in a b c; do sprite create potluck-node-$n --skip-console; done
sprite create potluck-hub --skip-console
for n in a b c; do
  sprite exec -s potluck-node-$n --no-stdin --file scripts/sprite_setup.sh:/tmp/setup.sh -- env ROLE=node bash /tmp/setup.sh &
done
sprite exec -s potluck-hub --no-stdin --file scripts/sprite_setup.sh:/tmp/setup.sh -- env ROLE=hub bash /tmp/setup.sh &
wait

# 2. Join every Sprite to the Fly private network.
#    MESH_REGION is the Fly region your Sprites run in; on a Sprite,
#    `curl -s https://debug.fly.dev | grep -i fly-region` prints it.
for s in potluck-hub potluck-node-a potluck-node-b potluck-node-c; do
  MESH_REGION=sjc scripts/deploy.sh mesh $s
done

# 3. Choose a deployment key, point nodes at the hub, and start the services.
printf 'POTLUCK_KEY=%s\nPOTLUCK_HUB_URL=http://sprite-potluck-hub._peer.internal:8080\n' "$(openssl rand -hex 16)" > .env
scripts/deploy.sh hub potluck-hub
scripts/deploy.sh node potluck-node-a maya notes/maya.txt
scripts/deploy.sh node potluck-node-b sam notes/sam.txt
scripts/deploy.sh node potluck-node-c delphine notes/delphine.txt

# 4. Open the page from your machine.
scripts/local.sh
```

`scripts/local.sh` forwards the hub and node ports to your machine, holds a session open on each Sprite so that none of them pauses, and prints the page address. The page reads the plan and scores from the hub and each note from its own node. Adapters never pass through your machine. A node takes about 3 to 8 minutes to load its models after it starts, provided a session is open on it; the page shows a household once its adapters have arrived.

### Connectors

Add both once in the Fly dashboard under Sprites, Connectors, with access set to Name Prefix `potluck-`:

- Anthropic, for the host agent. The API key stays with the connector.
- Custom API, for the mesh. Base API URL `https://api.fly.io`; access token the output of `fly tokens create wireguard -x 24h --org <org>`, including the leading `FlyV1 `; header prefix blank, so the token is sent as it is.

`scripts/deploy.sh mesh` fetches the Fly6PN installer at the commit that was reviewed, checks its hash, and runs it without prompting. `scripts/deploy.sh mesh <sprite> uninstall` removes the tunnel and the WireGuard peer.

Set `POTLUCK_HOST_MODEL` or `POTLUCK_HOST_EFFORT` in `.env` before deploying the hub to change the agent's model or effort (defaults: `claude-opus-5-5`, `medium`).

Single-Sprite proofs: `scripts/smoke.py` (PyTorch only) and `scripts/bake_notes.py`, `scripts/adapters_to_gguf.py`, `scripts/smoke_llama.py` (llama.cpp answers).

## Tests

```bash
uv run --with pytest --with anthropic --with numpy --with gguf python -m pytest -q \
  tests/test_hub.py tests/test_node.py tests/test_host.py tests/test_route.py \
  tests/test_llama_serve.py tests/test_httpkit.py tests/test_gguf_lora.py      # anywhere
/home/sprite/doc-to-lora/.venv/bin/python -m pytest -q tests/test_d2l_cpu.py  # on a node Sprite
```

## Limits

- The local model is a 2-billion-parameter Gemma recalling facts from adapters, and it is wrong sometimes. It answers confidently when it is wrong, often with a detail from a neighbouring line. The agent is told this, double-checks what the plan leans on and lists what it could not establish, but a wrong answer can still reach a plan. Read the plan as a draft for people to check.
- Recall depends on how few line adapters are switched on. The agent asks one line at a time. The scoreboard and the question box send each question to one household, whose Sprite picks at most three lines by word matching; a question that shares no telling word with the note falls back to all of the household's lines, where recall is clearly worse.
- A line adapter answers any question, including ones its line says nothing about, and yes/no questions come back wrong often. The agent is told to read a line first and ask only about what the reading mentioned.
- The fleet works only while a session is open on every Sprite (`scripts/local.sh`). Left alone, the Sprites pause and nothing is baked, sent or answered until someone connects again.
- A node sends its adapters again only when its note changes or it restarts. If the hub loses its files, the node does not notice.
- The menu shows that an adapter gives away its line: asked what the text says, the model returns the line nearly word for word.
- A note is at most 8 lines of at most 44 tokens (about 30 words), one fact per line. Longer bakes need more memory than an 8 GB Sprite has, and a line with two facts reads back with one missing.
- Graded on three hand-written notes of eight lines each. Other writing styles, longer notes and other kinds of facts are not measured.
- The hub and Claude see every question and every answer. An answer is a fact from a note, so the facts the agent asks about do reach Claude; what never leaves a household is the note itself and everything nobody asked about. A household's Sprite also sees the questions asked of it.
- An adapter is derived from the note. It is far smaller and not human-readable, but it is not a proof of privacy: anyone holding it can ask the model what it learned.
- llama.cpp loads adapters at start, so each change restarts it.
- Baking and answering do not fit on one 8 GB Sprite together (about 6.8 GB and 3 GB).
- Every endpoint except the page and `/health` requires the deployment key, and that key is the only check: anything else on the organization's private network can reach the services' port.
- A WireGuard peer outlives its Sprite. Uninstall the mesh before destroying a Sprite, or remove the peer with `fly wireguard remove`.
- A Sprite that runs out of memory restarts and loses files written shortly before. Chunk files are synced to disk before the hub is told about them.
- The context encoder runs unquantised, while the D2L checkpoint was trained with a 4-bit encoder.
- Gemma comes from the ungated `unsloth/gemma-2-2b-it` mirror; use of the weights is subject to Google's Gemma terms.

## Credits

- [Doc-to-LoRA](https://github.com/SakanaAI/doc-to-lora) by Sakana AI (MIT): hypernetwork code and the `gemma_2b_d2l` checkpoint.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), release `b12844`.
- [Sprites Fly6PN](https://github.com/symkat/sprites-fly6pn) by symkat: joins a Sprite to the Fly private network.
- Claude by Anthropic, through the official Python SDK.
- Gemma-2-2b-it by Google.
