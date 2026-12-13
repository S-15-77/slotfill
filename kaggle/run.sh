#!/bin/bash
# Run from the unpacked project folder on Kaggle: bash kaggle/run.sh smoke|train|dev|baseline-dev|test|validity
set -euo pipefail
OUT=${OUT:-/kaggle/working/outputs}
ADAPTERS=${ADAPTERS:-$OUT/adapters}
SMALL=Qwen/Qwen3-4B SMALL_REV=1cfa9a7208912126459214e8b04321603b3df60c
BIG=${BIG:-Qwen/Qwen3-32B-AWQ} BIG_REV=${BIG_REV:-0499c3ac83fdef8810b907a23894ba91e95eddd8}
EXAMPLES=${EXAMPLES:-3}
P=data/processed
NOTHINK='{"chat_template_kwargs": {"enable_thinking": false}}'
EXTRA=${EXTRA:-$NOTHINK}
mkdir -p "$OUT"
SERVER=""
stop() { if [ -n "$SERVER" ]; then kill "$SERVER" 2>/dev/null || true; wait "$SERVER" 2>/dev/null || true; SERVER=""; fi; }
trap stop EXIT

serve() { # model revision [vllm flags]; sets STARTUP in seconds, excluding the download
  local model=$1 rev=$2; shift 2
  stop
  hf download "$model" --revision "$rev" > /dev/null
  local begin=$SECONDS
  vllm serve "$model" --revision "$rev" --dtype half --max-model-len 10240 --port 8000 "$@" > "$OUT/vllm.log" 2>&1 &
  SERVER=$!
  until curl -sf localhost:8000/health > /dev/null; do
    kill -0 "$SERVER" 2>/dev/null || { tail -40 "$OUT/vllm.log"; echo "vLLM failed to start"; exit 1; }
    sleep 3
  done
  STARTUP=$((SECONDS - begin))
}
serve_small() { serve "$SMALL" "$SMALL_REV" --enable-lora --max-lora-rank 16 --lora-modules "$@"; GPUS=1; }
serve_big() { serve "$BIG" "$BIG_REV" --tensor-parallel-size 2 --gpu-memory-utilization 0.92 --max-num-seqs 16 ${BIG_FLAGS:-}; GPUS=2; }

ask() { # data out model style [flags]
  local data=$1 out=$2 model=$3 style=$4; shift 4
  python -m slotfill.run "$data" "$OUT/$out" --url http://localhost:8000/v1 --model "$model" --style "$style" \
    --extra "$EXTRA" --gpus "$GPUS" --startup-s "$STARTUP" "$@"
}
test_arm() { # name model style [flags]: latency first, so no test invoice is already cached
  local name=$1 model=$2 style=$3; shift 3
  ask $P/test.jsonl "test/$name.jsonl" "$model" "$style" --constrained --concurrency 1 "$@"
  ask $P/test.jsonl "test/$name-free.jsonl" "$model" "$style" --concurrency 16 "$@"
  ask $P/dev.jsonl "test/$name-throughput.jsonl" "$model" "$style" --constrained --concurrency 16 "$@"
}
check_lock() {
  python - <<'PY'
import hashlib, json
want = json.load(open("data/processed/test.lock.json"))["sha256"]
assert hashlib.sha256(open("data/processed/test.jsonl", "rb").read()).hexdigest() == want, "test set changed after lock"
PY
}

pip install -q -r kaggle/requirements.txt
pip freeze > "$OUT/versions.txt"

case $1 in
smoke)
  for _ in $(seq 16); do cat kaggle/smoke.jsonl; done > /tmp/smoke-train.jsonl
  python -m slotfill.train /tmp/smoke-train.jsonl "$ADAPTERS/smoke" --epochs 1
  serve_small smoke="$(ls -d "$ADAPTERS"/smoke/checkpoint-*)"
  ask kaggle/smoke.jsonl smoke/adapter.jsonl smoke short --constrained
  ask kaggle/smoke.jsonl smoke/small.jsonl "$SMALL" full --constrained
  serve_big
  ask kaggle/smoke.jsonl smoke/big.jsonl "$BIG" full --constrained
  nvidia-smi
  cat "$OUT"/smoke/*.jsonl ;;
train)
  CUDA_VISIBLE_DEVICES=0 python -m slotfill.train $P/train.jsonl "$ADAPTERS/full" --epochs "${EPOCHS:-3}" > "$OUT/train-full.log" 2>&1 & A=$!
  CUDA_VISIBLE_DEVICES=1 python -m slotfill.train $P/train_small.jsonl "$ADAPTERS/small" --epochs "${EPOCHS:-3}" > "$OUT/train-small.log" 2>&1 & B=$!
  FAILED=0; wait $A || FAILED=1; wait $B || FAILED=1
  tail -5 "$OUT"/train-*.log; exit $FAILED ;;
dev)
  MODULES=()
  for d in "$ADAPTERS"/{full,small}/checkpoint-*; do MODULES+=("$(basename "$(dirname "$d")")-${d##*-}=$d"); done
  serve_small "${MODULES[@]}"
  SCORE=()
  for m in "${MODULES[@]}"; do
    name=${m%%=*}
    ask $P/dev.jsonl "dev/$name.jsonl" "$name" short --constrained --concurrency 16
    SCORE+=("$name=$OUT/dev/$name.jsonl")
  done
  python -m slotfill.score $P/dev.jsonl "${SCORE[@]}" ;;
baseline-dev)
  serve_big
  ask $P/dev.jsonl "dev/big-${TAG:?set TAG to the prompt revision}.jsonl" "$BIG" full --examples "$EXAMPLES" --constrained --concurrency 16
  python -m slotfill.score $P/dev.jsonl "big=$OUT/dev/big-$TAG.jsonl" ;;
test)
  check_lock
  serve_small full="${FULL_CKPT:?}" small="${SMALL_CKPT:?}"
  test_arm adapter full short
  test_arm adapter-1000 small short
  test_arm untuned "$SMALL" full --examples "$EXAMPLES"
  serve_big
  test_arm baseline "$BIG" full --examples "$EXAMPLES" ;;
validity)
  serve_small full="${FULL_CKPT:?}"
  ask $P/unlabeled.jsonl validity.jsonl full short --constrained --concurrency 16
  python - "$OUT/validity.jsonl" <<'PY'
import sys
from slotfill.data import read_jsonl
from slotfill.schema import validate
rows = read_jsonl(sys.argv[1])
bad = [r["id"] for r in rows if validate(r["raw"]) is None]
print(f"{len(bad)} invalid of {len(rows)}", bad[:20])
PY
  ;;
*) echo "unknown step: $1"; exit 1 ;;
esac
