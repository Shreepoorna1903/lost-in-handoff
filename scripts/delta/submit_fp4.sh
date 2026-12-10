#!/bin/bash
# Submit the FP4 runs on Delta, one Slurm job per condition x model, all at once.
#
#   bash scripts/delta/submit_fp4.sh                 # main 8B grid + structured handoffs + Qwen3-14B
#   bash scripts/delta/submit_fp4.sh main 14b        # only some blocks
#   bash scripts/delta/submit_fp4.sh 32b             # Qwen3-32B (pull it on the login node first)
#   DRY=1 bash scripts/delta/submit_fp4.sh           # print the sbatch commands, submit nothing
#
# Blocks (30 tasks each, data/fp4_tasks.json):
#   main        Qwen3-8B: single-clean; clean, F1, F2, F4 x D0-D3; F3-D0 (control)       18 jobs
#   structured  Qwen3-8B, structured handoffs with sources: S-clean, S-F1, S-F2, S-F4 (D0)  4 jobs
#   14b         Qwen3-14B: clean-D0, clean-D3, F2-D0, F4-D0, F4-D3                        5 jobs
#   32b         Qwen3-32B: the same 5 conditions, 2 shards per GPU                        5 jobs
# Each fault condition comes with the clean run of the same defense, which its fault-induced failures
# are measured against. Job IDs are appended to $WORK/logs/fp4_jobs.txt.
# Results: $WORK/runs/fp4/<model>/<condition>/task<ID>__trial0.json. Resubmitting a block resumes it.

set -eu
cd "$(dirname "$0")/../.."
WORK=${WORK:-/work/hdd/bjff/$USER}
mkdir -p "$WORK/logs"
LIST="$WORK/logs/fp4_jobs.txt"

MAIN=(single-clean clean-D0 clean-D1 clean-D2 clean-D3
      F1-D0 F1-D1 F1-D2 F1-D3 F2-D0 F2-D1 F2-D2 F2-D3 F4-D0 F4-D1 F4-D2 F4-D3 F3-D0)
STRUCTURED=(S-clean-D0 S-F1-D0 S-F2-D0 S-F4-D0)
MODEL_BLOCK=(clean-D0 clean-D3 F2-D0 F4-D0 F4-D3)

submit() {  # model parallel time condition...
  local model=$1 par=$2 time=$3; shift 3
  for c in "$@"; do
    local cmd=(sbatch --parsable --job-name="fp4-${model/:/-}-$c" --time="$time"
               --export=ALL,COND="$c",MODEL="$model",PARALLEL="$par" scripts/delta/run_condition.sbatch)
    if [ "${DRY:-0}" = 1 ]; then echo "${cmd[*]}"; continue; fi
    local id; id=$("${cmd[@]}")
    echo "$id $model $c" | tee -a "$LIST"
  done
}

BLOCKS=("$@"); [ ${#BLOCKS[@]} -eq 0 ] && BLOCKS=(main structured 14b)
for b in "${BLOCKS[@]}"; do
  case $b in
    main)       submit qwen3:8b 4 04:00:00 "${MAIN[@]}" ;;
    structured) submit qwen3:8b 4 04:00:00 "${STRUCTURED[@]}" ;;
    14b)        submit qwen3:14b 4 06:00:00 "${MODEL_BLOCK[@]}" ;;
    32b)        submit qwen3:32b 2 10:00:00 "${MODEL_BLOCK[@]}" ;;
    *) echo "unknown block $b (main, structured, 14b, 32b)"; exit 1 ;;
  esac
done
[ "${DRY:-0}" = 1 ] || echo "job IDs appended to $LIST"
