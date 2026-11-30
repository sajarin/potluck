# Measurements

All numbers are from Sprites with 8 vCPU and no GPU, taken on 2026-11-29. Reports are in `results/`.

## Recall

`results/recall.json`: 43 questions about the three notes, graded by substring match.

| Adapters switched on for a question | Correct |
|---|---|
| None (plain Gemma) | 0/43 |
| All 24 lines of all three households | 16/43 |
| All 8 lines of the right household | 32/43 |
| Only the line that states the fact | 41/43 |
| Lines picked by the household's Sprite, live fleet | 42/43 (1.44 lines used on average) |

Recall falls quickly as line adapters are stacked, and the wrong answers are confident mix-ups between lines. That is why a question is answered with one line, or the few lines its household's Sprite picks. The first four rows were measured on one Sprite before three of Delphine's lines were reworded; the last row is the deployed fleet with the notes in `notes/`.

## The plan

`results/coordinator.json`: the live fleet, driven through the HTTP API.

- Scoreboard: 9/9 with adapters, 0/9 plain Gemma, graded in 11.6 s.
- Full plan: 129 s for 48 questions in 3 turns, of which Claude took 60 s. The agent read all 24 lines and confirmed each with a second question. 22 of the 24 readings carried every fact of their line; two dropped the name of the person the line is about, and the plan lists that as unknown instead of guessing.
- The plan it wrote has Maya or Jon collecting the bakery order on Wednesday between 2 and 5 pm because Delphine's car is in the shop, the car seat from Delphine's closet going into the van before the airport run, and Thursday's oven in order: turkey until 2:30 pm, pumpkin pie until 3:15, mac and cheese until 3:40, dinner at 4. It lists the peanut salad against Theo's allergy, the pork stuffing against Sam and Maya, and gluten against Priya.
- Sam's flight changed from 6:40 pm to 9:15 pm: a new plan 27 s after the edit was sent. The agent asked 3 questions, all of Sam's changed line, and the plan opens with "Jon has to do the airport run because Maya doesn't drive after 8 pm". Changing it back: 28 s, 4 questions.
- The same run with `POTLUCK_HOST_MODEL=claude-haiku-5-5` (`results/coordinator-haiku.json`, one run): full plan 120 s for 43 questions in 3 turns, of which Claude took 36 s; flight edit to new plan 24.7 s; changing it back 20.2 s. The plan had the same bakery pickup, car seat and airport run, named Uncle Walt as the guest who needs a sugar-free dessert, and put the mac and cheese in the oven before the pumpkin pie. It was more cautious about the peanut noodle salad ("check the recipe first") and left out how to recognise Sam. The deployed hub runs this model.
- Baking one new line took 2.1 to 2.2 s, three new lines 4.2 s; sending them to the hub took 1.9 to 2.5 s including the llama.cpp restart (1.5 to 1.9 s with 25 adapters loaded). One answer takes about 1.2 s, a line read back about 1.7 s.

## First attempts

The agent's first version asked each household open questions and let the household's Sprite pick the lines. With real adapter answers it used all 48 questions and the plan was wrong (dinner at Maya's house at 1 pm, Maya without a car): a question about something a note does not contain gets a confident invention. Reading one line at a time, from a menu the adapters themselves produce, replaced it. Yes/no questions also failed ("Can Jon drive at night?" was answered no from the line that says he can), so the agent is told not to ask them.

## Sprites pause when idle

A Sprite is frozen when nothing is connected to it. A running service does not prevent that, and traffic from the private network does not wake it. Without a session open on each Sprite, nodes took 10 to 17 minutes to load, a first bake took 8 to 31 minutes, a 9.6 MB upload took between 27 s and several minutes or timed out, and one llama.cpp restart took 113 s. With a session open on each, the same upload took 1.2 s. `scripts/local.sh` therefore holds one session open on every Sprite.

## Earlier slices

One node holds the hypernetwork and Gemma in 6.5 GB and bakes at 6.8 GB; the hub's llama.cpp uses about 3.2 GB with 25 adapters. Answers from llama.cpp run at 11.7 to 17.3 tokens/s, against about 0.9 tokens/s for the same adapters in PyTorch. Adapter file: 9.59 MB per line, rank 8 on `down_proj` of all 26 layers. `results/fleet.json` and `results/mesh.json` are from the earlier three-fact version of the demo.
