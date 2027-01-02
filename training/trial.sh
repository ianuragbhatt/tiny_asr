#!/usr/bin/env bash
# Start a fine-tuning run in the background, or go on with one that stopped:  ./trial.sh NAME RATE STEPS MIX_FOLDER [CHECKPOINT]
#     NAME         named after its page, such as 007-first-trial-a. Everything goes to work/exp/NAME
#     RATE         the highest learning rate, such as 0.0135
#     MIX_FOLDER   made by make_mix.py
#     CHECKPOINT   train for the 4-bit file, from this checkpoint. Such a run cannot go on when it stopped
# The run ends by itself with "Done!", or with an error when the loss is no longer a number. The log is work/exp/NAME/run.log.
set -euo pipefail
cd "$(dirname "$0")"
export WORK=${WORK:-$PWD/work}
[ -e "$4/mix.json" ] || { echo "$4 has no mix.json"; exit 1; }
[ -z "$(docker ps -q --filter "name=^tinyasr-$1\$")" ] || { echo "$1 is already running"; exit 1; }
mkdir -p "$WORK/exp/$1"
LOG=$WORK/exp/$1/run.log
NAME=tinyasr-$1 setsid nohup bash -c './container.sh .venv/bin/python finetune.py "$@"; echo "exit $?"' trial "$@" >> "$LOG" 2>&1 < /dev/null &
echo "Started. Watch it with: grep -E 'validation:|, batch [0-9]|small|exit|rror' $LOG"
