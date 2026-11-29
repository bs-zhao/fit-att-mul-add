#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
OUT="$ROOT/outputs/krajbich2010_final3"
LOG="$OUT/slurm"
mkdir -p "$LOG"
cd "$HERE"
FAMILIES=(ddm race all)
for family in "${FAMILIES[@]}"; do
 python -u s4.py --family "$family" --dry-run >/dev/null
done
for family in "${FAMILIES[@]}"; do
 if [[ "$family" == "all" ]]; then TARGET="$OUT/classifier/formal"; elif [[ "$family" == "ddm" ]]; then TARGET="$OUT/classifier/aDDM_1__aDDM_2__aDDM_t__aDDM_g/formal"; else TARGET="$OUT/classifier/aRACE_1__aRACE_2__aRACE_t__aRACE_g/formal"; fi
 if [[ -f "$TARGET/best.keras" || -f "$TARGET/metadata.json" ]]; then echo "S4 already present for $family; refusing duplicate batch." >&2; exit 2; fi
done
for family in "${FAMILIES[@]}"; do
 j4=$(sbatch --parsable --account="${ACCOUNT:-PDE0114}" --gres=gpu:1 --cpus-per-task=4 --time="${S4_TIME:-100:00:00}" --mem="${S4_MEM:-64G}" --job-name="F3-krajbich2010-S4-${family}" --output="$LOG/s4_${family}_%j.out" --error="$LOG/s4_${family}_%j.err" --wrap="cd '$HERE' && python -u s4.py --family $family")
 j5=$(sbatch --parsable --account="${ACCOUNT:-PDE0114}" --gres=gpu:1 --cpus-per-task=4 --time="${S5_TIME:-48:00:00}" --mem="${S5_MEM:-32G}" --dependency="afterok:$j4" --job-name="F3-krajbich2010-S5-${family}" --output="$LOG/s5_${family}_%j.out" --error="$LOG/s5_${family}_%j.err" --wrap="cd '$HERE' && python -u s5.py --family $family")
 j6=$(sbatch --parsable --account="${ACCOUNT:-PDE0114}" --gres=gpu:1 --cpus-per-task=4 --time="${S6_TIME:-08:00:00}" --mem="${S6_MEM:-32G}" --dependency="afterok:$j5" --job-name="F3-krajbich2010-S6-${family}" --output="$LOG/s6_${family}_%j.out" --error="$LOG/s6_${family}_%j.err" --wrap="cd '$HERE' && python -u s6.py --family $family")
 echo "$family: S4=$j4 -> S5=$j5 -> S6=$j6"
done
