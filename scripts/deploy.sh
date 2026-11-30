#!/usr/bin/env bash
# Deploy Potluck services to Sprites prepared with scripts/sprite_setup.sh.
#
#   scripts/deploy.sh mesh <sprite> [install|status|uninstall]   join the Fly private network
#   scripts/deploy.sh hub  <sprite>                              answer service and host agent, port 8080
#   scripts/deploy.sh node <sprite> <household> <note-file>      bake service, port 8080
#
# The deployment key comes from POTLUCK_KEY in ./.env (never committed).
# POTLUCK_HUB_URL in ./.env is where nodes send their adapters. On the private
# network that is http://sprite-<hub sprite>._peer.internal:8080.
#
# mesh: Sprites have no private network of their own. Sprites Fly6PN
# (github.com/symkat/sprites-fly6pn) joins a Sprite to the Fly organization's
# 6PN as a WireGuard peer named sprite-<sprite>._peer.internal. It registers
# the peer through a Custom API connector for https://api.fly.io that the
# Sprite is allowed to use, so no Fly token is ever stored on the Sprite.
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a
: "${POTLUCK_KEY:?POTLUCK_KEY missing from .env}"

role="${1:?role: mesh, hub or node}"
sprite="${2:?sprite name}"
app=/home/sprite/potluck

uploads=()
for file in potluck/__init__.py potluck/httpkit.py potluck/facts.py potluck/gguf_lora.py \
            potluck/llama_serve.py potluck/d2l_cpu.py potluck/route.py potluck/node.py potluck/hub.py potluck/host.py potluck/web/index.html; do
  uploads+=(--file "$file:$app/$file")
done

case "$role" in
  node)
    name="${3:?household name, for example maya}"
    note="${4:?note file}"
    d2l=/home/sprite/doc-to-lora
    args="-m,potluck.node,--name,$name,--note,/home/sprite/potluck-data/note.txt,--d2l-repo,$d2l"
    args+=",--checkpoint,$d2l/trained_d2l/gemma_2b_d2l/checkpoint-20000/pytorch_model.bin"
    args+=",--base-model,/home/sprite/models/gemma-2-2b-it"
    env="POTLUCK_KEY=$POTLUCK_KEY,PYTHONPATH=$app,PYTHONUNBUFFERED=1,TOKENIZERS_PARALLELISM=false,HF_HUB_OFFLINE=1"
    [ -n "${POTLUCK_HUB_URL:-}" ] && env+=",POTLUCK_HUB_URL=$POTLUCK_HUB_URL"
    # The hub asks each node which note lines a question is about, so it needs the
    # node's address. On the private network that is the Sprite's peer name.
    node_url="${POTLUCK_NODE_URL:-}"
    case "${POTLUCK_HUB_URL:-}" in *._peer.internal*) node_url="${node_url:-http://sprite-$sprite._peer.internal:8080}" ;; esac
    [ -n "$node_url" ] && env+=",POTLUCK_NODE_URL=$node_url"
    sprite exec -s "$sprite" --no-stdin "${uploads[@]}" --file "$note:/tmp/potluck-note.txt" -- bash -c "
      set -e
      mkdir -p /home/sprite/potluck-data
      cp /tmp/potluck-note.txt /home/sprite/potluck-data/note.txt
      sprite-env services delete potluck-node >/dev/null 2>&1 || true
      sprite-env services create potluck-node --cmd $d2l/.venv/bin/python --args '$args' \
        --dir $d2l --env '$env' --http-port 8080 --no-stream >/dev/null
      sprite-env services get potluck-node | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d.get(\"name\"), json.dumps(d.get(\"state\")))'"
    ;;
  hub)
    args="-m,potluck.hub,--server,/home/sprite/llama/llama-b12844/llama-server"
    args+=",--model,/home/sprite/models/gemma-2-2b-it-Q8_0.gguf,--data,/home/sprite/potluck-hub-data"
    env="POTLUCK_KEY=$POTLUCK_KEY,PYTHONUNBUFFERED=1"
    [ -n "${POTLUCK_HOST_MODEL:-}" ] && env+=",POTLUCK_HOST_MODEL=$POTLUCK_HOST_MODEL"
    [ -n "${POTLUCK_HOST_EFFORT:-}" ] && env+=",POTLUCK_HOST_EFFORT=$POTLUCK_HOST_EFFORT"
    sprite exec -s "$sprite" --no-stdin "${uploads[@]}" -- bash -c "
      set -e
      sprite-env services delete potluck-hub >/dev/null 2>&1 || true
      sprite-env services create potluck-hub --cmd /home/sprite/potluck-venv/bin/python --args '$args' \
        --dir $app --env '$env' --http-port 8080 --no-stream >/dev/null
      sprite-env services get potluck-hub | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d.get(\"name\"), json.dumps(d.get(\"state\")))'"
    ;;
  mesh)
    # The installer is fetched at the commit that was read and checked against
    # its hash before it runs. FLY6PN_YES=1 answers its one confirmation. The peer
    # is named after the Sprite, which the installer cannot always detect.
    # MESH_REGION picks the WireGuard gateway region. Set it to the region the
    # Sprites run in: the installer's own guess is made from the connector
    # gateway's location, not the Sprite's. MESH_REPLACE=1 recreates the peer.
    action="${3:-install}"
    commit=cf1618d5e96ab6a8da231e4aa282cd925b39f7ef
    sha256=3c49d4b3530d42a67d03428e6745a0a4ae327ed007334f66d8b5666992f8f97a
    sprite exec -s "$sprite" --no-stdin -- bash -c "
      set -e
      curl -fsSL https://raw.githubusercontent.com/symkat/sprites-fly6pn/$commit/install.sh -o /tmp/fly6pn-install.sh
      echo '$sha256  /tmp/fly6pn-install.sh' | sha256sum -c --quiet
      FLY6PN_YES=1 FLY_AUTH=connector FLY_PEER_NAME='sprite-$sprite' FLY_REGION='${MESH_REGION:-}' \
        FLY6PN_REPLACE_PEER='${MESH_REPLACE:-0}' bash /tmp/fly6pn-install.sh '$action'"
    ;;
  *) echo "unknown role: $role (mesh, hub or node)" >&2; exit 2 ;;
esac
