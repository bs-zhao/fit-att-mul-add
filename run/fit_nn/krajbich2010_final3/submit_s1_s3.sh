#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
OUT="$ROOT/outputs/krajbich2010_final3"
LOG="$OUT/slurm"
mkdir -p "$LOG"
cd "$HERE"
if [[ "${1:-}" == "race" ]]; then MODELS=(aRACE_g); else MODELS=(aDDM_1 aDDM_2 aDDM_t aDDM_g aRACE_1 aRACE_2 aRACE_t aRACE_g); fi
for model in "${MODELS[@]}"; do
 if [[ -e "$OUT/$model/formal/best.keras" || -e "$OUT/$model/formal/metadata.json" ]]; then echo "Existing S1 checkpoint/metadata for $model. Refusing duplicate." >&2; exit 2; fi
 python -u s1.py --model "$model" --dry-run >/dev/null
done
for model in "${MODELS[@]}"; do
 j1=$(sbatch --parsable --account="${ACCOUNT:-PDE0114}" --gres=gpu:1 --cpus-per-task=4 --time="${S1_TIME:-100:00:00}" --mem=64G --job-name="F3-krajbich2010-S1-${model}" --output="$LOG/s1_${model}_%j.out" --error="$LOG/s1_${model}_%j.err" --wrap="cd '$HERE' && python -u s1.py --model $model")
 j2=$(sbatch --parsable --account="${ACCOUNT:-PDE0114}" --gres=gpu:1 --cpus-per-task=4 --time="${S2_TIME:-08:00:00}" --mem=32G --dependency="afterok:$j1" --job-name="F3-krajbich2010-S2-${model}" --output="$LOG/s2_${model}_%j.out" --error="$LOG/s2_${model}_%j.err" --wrap="cd '$HERE' && python -u s2.py --model $model")
 j3=$(sbatch --parsable --account="${ACCOUNT:-PDE0114}" --gres=gpu:1 --cpus-per-task=4 --time="${S3_TIME:-08:00:00}" --mem=32G --dependency="afterok:$j2" --job-name="F3-krajbich2010-S3-${model}" --output="$LOG/s3_${model}_%j.out" --error="$LOG/s3_${model}_%j.err" --wrap="cd '$HERE' && python -u s3.py --model $model")
 echo "$model: S1=$j1 -> S2=$j2 -> S3=$j3"
done
