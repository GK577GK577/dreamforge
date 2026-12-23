#!/usr/bin/env bash
# Reproduce every experiment. Safe to rerun: world-model runs resume from their last checkpoint. Three processes x two threads suits a 6-core CPU.
set -e
cd "$(dirname "$0")"
PY=${PY:-.venv/Scripts/python}
mkdir -p runs
batch() { # module prefix args...
  local mod=$1 name=$2; shift 2
  local pids=()
  for s in 0 1 2; do
    $PY -m dreamforge.$mod --name $name-s$s --seed $s "$@" >> runs/$name-s$s.txt 2>&1 & pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
}
case "${1:-all}" in
  ppo) batch ppo ppo ;;
  dream) batch train dream ;;
  nomem) batch train nomem --no-memory ;;
  ppo-long) batch ppo ppo-long --frames 1000000 --eval-every 50000 ;;
  all) for x in ppo dream ppo-long nomem; do "$0" $x; done ;;
esac
