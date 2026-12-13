#!/usr/bin/env bash
# Final tsrd_seq campaign (11 Dec 2026), all on one GPU: the open questions behind the LSTM + SupCon 12k reference.
#   s22_12k, s33_12k : the reference repeated at seeds 22 and 33 (the 12k gain rested on seed 11 alone)
#   s11_hinge_12k    : batch-all triplet at 12,000 steps, checkpoint by the hinge over all valid triplets
#   s11_12k_d32      : the reference with 32-dimensional embeddings (stare used 14 of 16 dimensions)
#   s11_12k_p20      : stare reference with patience 20 (patience 6 stopped it at step 6,250)
# Usage: GPU=1 PARALLEL=9 bash tsrd_seq_final.sh      (each run writes runs/<model>__<loss>__<tag>/train.log)
set -euo pipefail
GPU=${GPU:-1}
PARALLEL=${PARALLEL:-9}
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-$HOME/CAESAR/.venv/bin/python}
OUT=$HOME/tdc_runs/tsrd_seq
jobs() {  # mode model loss steps seed select tag embed_dim patience
  for mode in scan stare; do echo "$mode lstm triplet 12000 11 valid_hinge s11_hinge_12k 16 6"; done
  for seed in 22 33; do for mode in scan stare; do echo "$mode lstm supcon 12000 $seed loss s${seed}_12k 16 6"; done; done
  for mode in scan stare; do echo "$mode lstm supcon 12000 11 loss s11_12k_d32 32 6"; done
  echo "stare lstm supcon 12000 11 loss s11_12k_p20 16 20"
}
run_one() {
  read -r mode model loss steps seed select tag dim patience <<<"$1"
  dir="$OUT/$mode/runs/${model}__${loss}__${tag}"
  [ -f "$dir/meta.json" ] && { echo "$(date +%T) skip $dir (done)"; return 0; }
  mkdir -p "$dir"
  echo "$(date +%T) start $mode $model $loss steps=$steps seed=$seed select=$select dim=$dim patience=$patience tag=$tag"
  if CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
     "$PY" -u "$HERE/tsrd_seq.py" train --mode "$mode" --model "$model" --loss "$loss" --gpu 0 \
       --steps "$steps" --seed "$seed" --select "$select" --tag "$tag" --embed-dim "$dim" --patience "$patience" \
       > "$dir/train.log" 2>&1; then
    echo "$(date +%T) ok    $mode $model $loss $tag"
  else
    echo "$(date +%T) FAIL  $mode $model $loss $tag (see $dir/train.log)"
  fi
}
export -f run_one; export OUT GPU PY HERE
jobs | xargs -P "$PARALLEL" -I{} bash -c 'run_one "$@"' _ {}
echo "$(date +%T) campaign finished"
