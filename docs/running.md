# Running Potluck

## Setup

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
