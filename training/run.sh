#!/usr/bin/env bash
# Fine-tune the Hindi model:  ./run.sh NAME MIX DEV [END_STEP] [MAX_DURATION]
#     NAME          a new experiment folder in work/exp
#     MIX           JSON file: {"clips.jsonl.gz": share, ...}, with at least two files
#     DEV           clips to check on during training
#     END_STEP      the count starts at 1000, so 1200 trains 200 steps
#     MAX_DURATION  seconds of audio per step
set -euo pipefail
cd "$(dirname "$0")"
export WORK=${WORK:-$PWD/work} NAME=tinyasr-$1
PACK=$WORK/tinyasr/checkpoints/float32/hi-mr-ur
exec ./container.sh uv run python "$WORK/tinyasr/train/run.py" --icefall-root "$WORK/icefall" --config recipe.json \
    --exp-dir "$WORK/exp/$1" --init "$PACK/model.dequantized.safetensors" --partial-init --tok-dir "$PACK/tokenizer" \
    --mix "$2" --dev "$3" --langs hi,hi_deva,mr,mr_deva,ur \
    --start-step 1000 --end-step "${4:-1200}" --cooldown 100 --max-duration "${5:-600}" --save-every 100
