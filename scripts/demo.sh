#!/usr/bin/env bash
# Runs the full Phase 2 demo automatically (pull model):
# coordinator + 2 participants + CLI, each an independent process talking only through gRPC.
# Usage (from the project root, with the venv activated):  bash scripts/demo.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOGS="$ROOT/demo_logs"; mkdir -p "$LOGS"
PY="${PYTHON:-python}"
PIDS=(); cleanup() { kill "${PIDS[@]}" 2>/dev/null || true; }; trap cleanup EXIT

echo "== 1. Start the coordinator (gRPC server on :50050)"
(cd "$ROOT/phase2_distributed/python/coordinator" && exec "$PY" -u coordinator.py) > "$LOGS/coordinator.log" 2>&1 & PIDS+=($!)
sleep 1.5
echo "== 2. Start two independent participants (gRPC clients of the coordinator)"
node "$ROOT/phase2_distributed/node/participant.js" --id A --data 10,10,10 --interval 500 > "$LOGS/participant_A.log" 2>&1 & PIDS+=($!)
node "$ROOT/phase2_distributed/node/participant.js" --id B --data 30,30,30 --interval 500 > "$LOGS/participant_B.log" 2>&1 & PIDS+=($!)
sleep 1

cli() { (cd "$ROOT/phase2_distributed/python/cli" && printf "%b" "$1" | "$PY" cli.py) | grep -E "OK|Error|Experiment|Round|^  - " || true; }

echo "== 3. Register both participants using the CLI"
cli "register A\nregister B\nlist\n"
echo "== 4. Create a federated learning experiment"
OUT=$(cli "create 1 1.0\n"); echo "$OUT"
EXP=$(echo "$OUT" | grep -o 'exp-[0-9a-f]*' | head -1)
echo "== 5. Start the experiment and wait for the result"
cli "start $EXP\nwatch $EXP\n"
sleep 0.5

echo; echo "== Coordinator log (tasks sent, results received, aggregation)"; cat "$LOGS/coordinator.log"
echo; echo "== Participant logs (polling, local training, submission)"; cat "$LOGS/participant_A.log" "$LOGS/participant_B.log"

if grep -q "COMPLETED, global model = \[20.0\]" "$LOGS/coordinator.log"; then
  echo; echo "DEMO PASSED: global model = 20.0"
else
  echo; echo "DEMO FAILED: expected global model 20.0"; exit 1
fi
