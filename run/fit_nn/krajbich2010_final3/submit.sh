#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
DATASET="krajbich2010"
STAGE="${1:-}"
GROUP="${2:-}"
if [[ ! "$STAGE" =~ ^s[1-6]$ ]]; then echo "Usage: bash submit.sh <s1..s6> <all|three|ddm|race|aRACE_g|...>" >&2; exit 2; fi
case "$STAGE" in
 s[123])
   case "$GROUP" in
     all) ITEMS=(aDDM_1 aDDM_2 aDDM_t aDDM_g aRACE_1 aRACE_2 aRACE_t aRACE_g);;
     two) ITEMS=(aRACE_g aDDM_t);;
     aDDM_1|aDDM_2|aDDM_t|aDDM_g|aRACE_1|aRACE_2|aRACE_t|aRACE_g) ITEMS=("$GROUP");;
     *) echo "For S1-S3 use all|two|<model>" >&2; exit 2;;
   esac;;
 *)
   case "$GROUP" in
     three) ITEMS=(ddm race all);;
     ddm|race|all) ITEMS=("$GROUP");;
     *) echo "For S4-S6 use three|ddm|race|all" >&2; exit 2;;
   esac;;
esac
LOG="$ROOT/outputs/${DATASET}_final3/slurm"
mkdir -p "$LOG"
cd "$HERE"
for item in "${ITEMS[@]}"; do
  if [[ "$STAGE" =~ ^s[123]$ ]]; then ARGS=(--model "$item"); else ARGS=(--family "$item"); fi
  python -u "${STAGE}.py" "${ARGS[@]}" --dry-run >/dev/null
  job=$(sbatch --parsable --account="${ACCOUNT:-PDE0114}" --gres=gpu:1 --cpus-per-task=4 --mem="${MEM:-64G}" --time="${TIME:-100:00:00}" --job-name="F3-${DATASET}-${STAGE}-${item}" --output="$LOG/${STAGE}_${item}_%j.out" --error="$LOG/${STAGE}_${item}_%j.err" --wrap="cd '$HERE' && python -u ${STAGE}.py ${ARGS[*]}")
  echo "[SUBMITTED] $DATASET $STAGE $item job=$job"
done
