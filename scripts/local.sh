#!/usr/bin/env bash
# Open the fleet to a browser on this machine: forward the hub and node ports,
# and keep the Sprites running. Nothing here carries adapters; nodes send them
# to the hub themselves over the Fly private network. Stop with Ctrl-C; the
# forwards and the sessions stop too.
#
# A Sprite pauses when nothing is connected to it, and traffic from the private
# network does not count: a paused node bakes nothing and a paused hub receives
# nothing. So while this script runs it holds one session open on each Sprite.
#
#   scripts/local.sh            # hub potluck-hub; households maya, sam, delphine on potluck-node-a/b/c
#
# The page talks to the hub for scores and to each node for that node's note.
set -euo pipefail
cd "$(dirname "$0")/.."

HUB_SPRITE="${HUB_SPRITE:-potluck-hub}"
# sprite-suffix:household, as deployed with scripts/deploy.sh node
NODES="${NODES:-a:maya b:sam c:delphine}"

trap 'kill $(jobs -p) 2>/dev/null' EXIT INT TERM

stay_awake() {  # a session that prints now and then keeps its Sprite from pausing
  sprite exec -s "$1" --no-stdin -- bash -c 'while true; do date +%H:%M:%S; sleep 20; done' >/dev/null 2>&1 &
}

sprite proxy -s "$HUB_SPRITE" 8787:8080 &
stay_awake "$HUB_SPRITE"
port=8101
node_urls=""
for pair in $NODES; do
  sprite proxy -s "potluck-node-${pair%%:*}" "$port:8080" &
  stay_awake "potluck-node-${pair%%:*}"
  node_urls+="${node_urls:+,}${pair##*:}@http://localhost:$port"
  port=$((port + 1))
done

until curl -s --max-time 5 -o /dev/null http://localhost:8787/health; do sleep 1; done
echo "Scoreboard: http://localhost:8787/#nodes=$node_urls"
echo "Enter the key from .env when the page asks for it."
wait
