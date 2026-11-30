#!/usr/bin/env bash
# Final3: S4 -> S5 -> S6 for DDM4, RACE4, ALL8, plus prior RACE-Add -> DDM4.
# Cross is held until DDM4 S4 succeeds, independently of S5/S6.
# Usage: bash submit_s4_s6_cross_prior.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
DATASET="krajbich2010"
OUT="$ROOT/outputs/${DATASET}_final3"
LOG="$OUT/slurm"
ACCOUNT="${ACCOUNT:-PDE0114}"
mkdir -p "$LOG"
cd "$HERE"
command -v sbatch >/dev/null || { echo "sbatch is required" >&2; exit 1; }

# Preflight every selected classifier before submitting any job.
for family in ddm race all; do
  python -u s4.py --family "$family" --dry-run >/dev/null
  case "$family" in
    ddm) target="$OUT/classifier/aDDM_1__aDDM_2__aDDM_t__aDDM_g/formal";;
    race) target="$OUT/classifier/aRACE_1__aRACE_2__aRACE_t__aRACE_g/formal";;
    all) target="$OUT/classifier/formal";;
  esac
  if [[ -e "$target/best.keras" || -e "$target/metadata.json" ]]; then
    echo "[ERROR] Final3 S4 output exists for $family: $target; refusing duplicate training." >&2
    exit 2
  fi
done
python -u cross_race_add_vs_ddm4.py --dry-run >/dev/null
CROSS="$OUT/cross_architecture/generated_aRACE_g__tested_DDM4/formal/seed_20261102"
if [[ -e "$CROSS" ]]; then
  echo "[ERROR] Cross output already exists: $CROSS; refusing duplicate experiment." >&2
  exit 2
fi

for family in ddm race all; do
  j4=$(sbatch --parsable --account="$ACCOUNT" --gres=gpu:1 --cpus-per-task=4 \
    --time="${S4_TIME:-100:00:00}" --mem="${S4_MEM:-64G}" \
    --job-name="F3-${DATASET}-S4-${family}" \
    --output="$LOG/s4_${family}_%j.out" --error="$LOG/s4_${family}_%j.err" \
    --wrap="cd '$HERE' && python -u s4.py --family $family")
  j5=$(sbatch --parsable --account="$ACCOUNT" --gres=gpu:1 --cpus-per-task=4 \
    --time="${S5_TIME:-48:00:00}" --mem="${S5_MEM:-32G}" \
    --dependency="afterok:$j4" --job-name="F3-${DATASET}-S5-${family}" \
    --output="$LOG/s5_${family}_%j.out" --error="$LOG/s5_${family}_%j.err" \
    --wrap="cd '$HERE' && python -u s5.py --family $family")
  j6=$(sbatch --parsable --account="$ACCOUNT" --gres=gpu:1 --cpus-per-task=4 \
    --time="${S6_TIME:-08:00:00}" --mem="${S6_MEM:-32G}" \
    --dependency="afterok:$j5" --job-name="F3-${DATASET}-S6-${family}" \
    --output="$LOG/s6_${family}_%j.out" --error="$LOG/s6_${family}_%j.err" \
    --wrap="cd '$HERE' && python -u s6.py --family $family")
  echo "[SUBMITTED] $family: S4=$j4 -> S5=$j5 -> S6=$j6"
  if [[ "$family" == "ddm" ]]; then
    cross=$(sbatch --parsable --account="$ACCOUNT" --gres=gpu:1 --cpus-per-task=4 \
      --time="${CROSS_TIME:-12:00:00}" --mem="${CROSS_MEM:-32G}" \
      --dependency="afterok:$j4" --job-name="F3-${DATASET}-CrossPrior" \
      --output="$LOG/cross_prior_%j.out" --error="$LOG/cross_prior_%j.err" \
      --wrap="cd '$HERE' && python -u cross_race_add_vs_ddm4.py --n ${CROSS_N:-1000} --batch-size ${CROSS_BATCH:-25}")
    echo "[SUBMITTED] RACE-Add prior -> DDM4: Cross=$cross (afterok DDM4 S4=$j4)"
  fi
done
echo "[OUTPUT] $OUT"
echo "[LOGS] $LOG"
echo "[NOTE] 10 jobs: S4-S6 (3 families) plus 1 prior-generated cross."
