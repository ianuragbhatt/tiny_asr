#!/usr/bin/env bash
# One fine-tuning run on the GPUs of two computers:  OTHER=HOST THERE=FOLDER ./trial_both.sh NAME RATE STEPS MIX_FOLDER [CHECKPOINT]
#     OTHER        ssh name of the second computer. Its address must be on the fast network between the two
#     THERE        folder for the copy on it, from its home folder. It needs no setup there, only Docker and the image
#     NAME ...     as for trial.sh
# It first copies what is missing there. The same command goes on with a run that stopped. Only this computer writes
# checkpoints. When one side fails, the other side is stopped too. The logs are work/exp/NAME/run.log and run.other.log.
set -euo pipefail
cd "$(dirname "$0")"
export OTHER THERE=$THERE/training NAME=tinyasr-$1 EXP=$PWD/work/exp/$1 WORLD_SIZE=2 MASTER_PORT=29500
there() { ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30 "$OTHER" "$@"; }
copy() { rsync -a --mkpath -e "ssh -o BatchMode=yes" "$@"; }

[ -e "$4/mix.json" ] || { echo "$4 has no mix.json"; exit 1; }
mkdir -p "$EXP"
exec 9>> "$EXP/run.log" # the lock of the run: a second start would stop the first one
flock -n 9 || { echo "$1 is already running"; exit 1; }
[ -z "$(docker ps -q --filter "name=^$NAME\$")$(there docker ps -q --filter "name=^$NAME\$")" ] ||
  { echo "$1 is already running, here or on $OTHER"; exit 1; }
address=$(getent ahostsv4 "$(ssh -G "$OTHER" | awk '/^hostname /{print $2}')" | awk 'NR==1{print $1}')
read -r NCCL_SOCKET_IFNAME MASTER_ADDR < <(ip route get "$address" | sed -n 's/.* dev \([^ ]*\) src \([^ ]*\).*/\1 \2/p')
export NCCL_SOCKET_IFNAME MASTER_ADDR

echo "Copying to $OTHER"
copy -R --exclude __pycache__ --exclude joined container.sh finetune.py recipe.json checks .venv \
  work/{tinyasr,icefall,k2-build,cuda,nvtx} "$(realpath --relative-to=. "$4")" ${5:+"$(realpath --relative-to=. "$5")"} "$OTHER:$THERE/"
copy --files-from="$4/audio.txt" .. "$OTHER:$THERE/../" # the trainer leaves out missing files without a word
last=$(find "$EXP" -name 'checkpoint-*.pt' -printf '%f\n' | sort -V | tail -1)
copy --delete-excluded --include "/${last:-none}" --exclude '*' "$EXP/" "$OTHER:$THERE/work/exp/$1/"

both() {
  RANK=0 ./container.sh .venv/bin/python finetune.py "$@" &
  there "cd $THERE && RANK=1 WORLD_SIZE=2 SAME_AS=$PWD NAME=$NAME MASTER_ADDR=$MASTER_ADDR MASTER_PORT=$MASTER_PORT \
    NCCL_SOCKET_IFNAME=$NCCL_SOCKET_IFNAME ./container.sh .venv/bin/python finetune.py $*" >> "$EXP/run.other.log" 2>&1 &
  wait -n && wait -n || { code=$?; docker rm -f "$NAME"; there docker rm -f "$NAME"; }
  wait
  echo "exit ${code:-0}"
}
setsid nohup bash -c "$(declare -f there both); both \"\$@\"" both "$@" >&9 2>&1 < /dev/null &
echo "Started. Watch it with: grep -E 'validation:|, batch [0-9]|small|exit|rror' $EXP/run.log"
