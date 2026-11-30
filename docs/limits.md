# Limits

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
