#!/usr/bin/env bash
# Final3: all datasets x (DDM4, RACE4, ALL8) S4 -> S5 -> S6,
# PLUS aRACE_g prior-generated -> DDM4 cross after DDM4 S4.
# 3 datasets x (9 S4-S6 jobs + 1 prior cross) = 30 Slurm jobs.
# Intentionally does not schedule S1-S3 or S3-fitted cross.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
DATASETS=(food_equal krajbich2010 tavares2017)
DDM_SUBDIR="aDDM_1__aDDM_2__aDDM_t__aDDM_g"
RACE_SUBDIR="aRACE_1__aRACE_2__aRACE_t__aRACE_g"
ACCOUNT="${ACCOUNT:-PDE0114}"
S4_TIME="${S4_TIME:-100:00:00}"
S5_TIME="${S5_TIME:-48:00:00}"
S6_TIME="${S6_TIME:-08:00:00}"
CROSS_TIME="${CROSS_TIME:-12:00:00}"
S4_MEM="${S4_MEM:-64G}"
S5_MEM="${S5_MEM:-32G}"
S6_MEM="${S6_MEM:-32G}"
CROSS_MEM="${CROSS_MEM:-32G}"
CROSS_N="${CROSS_N:-1000}"
CROSS_SEED="${CROSS_SEED:-20261102}"

command -v sbatch >/dev/null || { echo "[ERROR] sbatch is unavailable" >&2; exit 1; }
[[ "$CROSS_N" =~ ^[1-9][0-9]*$ ]] || { echo "[ERROR] CROSS_N must be positive" >&2; exit 2; }
[[ "$CROSS_SEED" =~ ^[0-9]+$ ]] || { echo "[ERROR] CROSS_SEED must be nonnegative" >&2; exit 2; }

classifier_folder() {
  case "$2" in
    ddm) printf '%s/classifier/%s/formal' "$1" "$DDM_SUBDIR";;
    race) printf '%s/classifier/%s/formal' "$1" "$RACE_SUBDIR";;
    all) printf '%s/classifier/formal' "$1";;
    *) echo "[ERROR] Unknown classifier family: $2" >&2; return 2;;
  esac
}

# Global preflight BEFORE submitting any of the 30 jobs.
# Existing output or metadata triggers a refusal instead of retraining.
for ds in "${DATASETS[@]}"; do
  dir="$HERE/${ds}_final3"
  out="$ROOT/outputs/${ds}_final3"
  [[ -d "$dir" ]] || { echo "[ERROR] Missing directory: $dir" >&2; exit 2; }
  for family in ddm race all; do
    folder="$(classifier_folder "$out" "$family")"
    if [[ -e "$folder/best.keras" || -e "$folder/metadata.json" || -e "$folder/final3_manifest.json" ]]; then
      echo "[ERROR] Existing Final3 S4 output for $ds/$family: $folder" >&2
      echo "[NOTE] Do not rerun training; submit only missing stages separately." >&2
      exit 2
    fi
    (cd "$dir" && python -u s4.py --family "$family" --dry-run >/dev/null)
  done
  crossdir="$out/cross_architecture/generated_aRACE_g__tested_DDM4/formal/seed_${CROSS_SEED}"
  if [[ -e "$crossdir" ]]; then
    echo "[ERROR] Cross output already exists: $crossdir" >&2
    exit 2
  fi
  (cd "$dir" && python -u cross_race_add_vs_ddm4.py --n "$CROSS_N" --seed "$CROSS_SEED" --dry-run >/dev/null)
done

submit() {
  local dir="$1" stage="$2" group="$3" time="$4" mem="$5" log="$6" dep="${7:-}"
  local dependency=()
  [[ -z "$dep" ]] || dependency=(--dependency="afterok:$dep")
  sbatch --parsable --account="$ACCOUNT" --gres=gpu:1 --cpus-per-task=4 \
    --time="$time" --mem="$mem" \
    --job-name="F3-${stage}-${group}" \
    --output="$log" \
    "${dependency[@]}" \
    --wrap="cd '$dir' && export KERAS_BACKEND=torch MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 && python -u ${stage}.py --family ${group}"
}

for ds in "${DATASETS[@]}"; do
  dir="$HERE/${ds}_final3"
  out="$ROOT/outputs/${ds}_final3"
  log="$out/slurm"
  mkdir -p "$log"
  for family in ddm race all; do
    j4="$(submit "$dir" s4 "$family" "$S4_TIME" "$S4_MEM" "$log/s4_${family}_%j.out")"
    j5="$(submit "$dir" s5 "$family" "$S5_TIME" "$S5_MEM" "$log/s5_${family}_%j.out" "$j4")"
    j6="$(submit "$dir" s6 "$family" "$S6_TIME" "$S6_MEM" "$log/s6_${family}_%j.out" "$j5")"
    echo "[SUBMITTED] $ds/$family: S4=$j4 -> S5=$j5 -> S6=$j6"
    if [[ "$family" == ddm ]]; then
      batch=25
      [[ "$ds" != tavares2017 ]] || batch=4
      cross="$(sbatch --parsable --account="$ACCOUNT" --gres=gpu:1 --cpus-per-task=4 \
        --time="$CROSS_TIME" --mem="$CROSS_MEM" \
        --dependency="afterok:$j4" \
        --job-name="F3-CrossPrior-${ds}" \
        --output="$log/cross_prior_%j.out" \
        --wrap="cd '$dir' && export KERAS_BACKEND=torch MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 && python -u cross_race_add_vs_ddm4.py --n $CROSS_N --seed $CROSS_SEED --batch-size $batch")"
      echo "[SUBMITTED] $ds/RACE-Add prior -> DDM4: job=$cross (afterok S4-DDM=$j4)"
    fi
  done
done
echo "[DONE] Scheduled 30 jobs: 27 S4-S6 + 3 prior-generated crosses; no S1-S3/S3-fitted jobs."
