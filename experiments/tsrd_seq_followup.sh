#!/usr/bin/env bash
# Seed-11 follow-up to the tsrd_seq grid (10 Dec 2026), all on one GPU.
#   s11_hinge : batch-all triplet, checkpoint chosen by the hinge over all valid triplets (--select valid_hinge)
#   s11_12k   : SupCon trained 3x longer (12,000 steps) at seed 11
#   s22, s33  : SupCon at seeds 22 and 33, to size the seed noise behind the seed-11 picks
# Usage: GPU=1 PARALLEL=8 bash tsrd_seq_followup.sh      (each run writes runs/<model>__<loss>__<tag>/train.log)
set -euo pipefail
GPU=${GPU:-1}
PARALLEL=${PARALLEL:-8}
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-$HOME/CAESAR/.venv/bin/python}
OUT=$HOME/tdc_runs/tsrd_seq
jobs() {
  for mode in scan stare; do for model in gru lstm; do
    echo "$mode $model supcon 12000 11 loss s11_12k"; done; done
  for mode in scan stare; do for model in gru lstm; do
    echo "$mode $model triplet 4000 11 valid_hinge s11_hinge"; done; done
  for seed in 22 33; do for mode in scan stare; do for model in gru lstm; do
    echo "$mode $model supcon 4000 $seed loss s$seed"; done; done; done
}
run_one() {
  read -r mode model loss steps seed select tag <<<"$1"
  dir="$OUT/$mode/runs/${model}__${loss}__${tag}"
  [ -f "$dir/meta.json" ] && { echo "$(date +%T) skip $dir (done)"; return 0; }
  mkdir -p "$dir"
  echo "$(date +%T) start $mode $model $loss steps=$steps seed=$seed select=$select tag=$tag"
  if CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
     "$PY" -u "$HERE/tsrd_seq.py" train --mode "$mode" --model "$model" --loss "$loss" --gpu 0 \
       --steps "$steps" --seed "$seed" --select "$select" --tag "$tag" > "$dir/train.log" 2>&1; then
    echo "$(date +%T) ok    $mode $model $loss $tag"
  else
    echo "$(date +%T) FAIL  $mode $model $loss $tag (see $dir/train.log)"
  fi
}
export -f run_one; export OUT GPU PY HERE
jobs | xargs -P "$PARALLEL" -I{} bash -c 'run_one "$@"' _ {}
echo "$(date +%T) campaign finished"
