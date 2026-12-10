#!/bin/bash
# One condition x one model on the FP4 task set, on one Delta GPU. Submitted by submit_fp4.sh;
# run by hand with:  sbatch --export=ALL,COND=clean-D0,MODEL=qwen3:8b scripts/delta/run_condition.sbatch
#
# Starts Ollama (Apptainer container) on the GPU, runs PARALLEL run_eval.py shards against it, and exits
# when they finish. run_eval.py skips finished trials, so a job that times out or is stopped can simply
# be submitted again and continues where it stopped.
#SBATCH --account=bjff-delta-gpu
#SBATCH --partition=gpuA100x4,gpuA40x4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48g
#SBATCH --time=04:00:00
#SBATCH --output=/work/hdd/bjff/%u/logs/%x-%j.out

set -u
: "${COND:?set COND, e.g. COND=clean-D0}"
MODEL=${MODEL:-qwen3:8b}
PARALLEL=${PARALLEL:-4}
TASK_ARGS=${TASK_ARGS:---task-file data/fp4_tasks.json}

PROJ=${PROJ:-/projects/bjff/$USER}
WORK=${WORK:-/work/hdd/bjff/$USER}
REPO=${REPO:-$PROJ/lost-in-handoff}
SIF=${SIF:-$PROJ/ollama.sif}
OUT=${OUT:-$WORK/runs/fp4}
mkdir -p "$WORK/logs" "$OUT"

cd "$REPO" && source .venv/bin/activate

export OLLAMA_MODELS=${OLLAMA_MODELS:-$PROJ/ollama-models}
export OLLAMA_HOST=127.0.0.1:$((11500 + SLURM_JOB_ID % 400))  # own port: other jobs may share the node
export OLLAMA_NUM_PARALLEL=$PARALLEL OLLAMA_KEEP_ALIVE=-1
# --env: the image sets OLLAMA_HOST=0.0.0.0:11434 itself, which would override ours (smoke job 25164418)
OLLAMA="apptainer exec --nv --bind /projects,/work --env OLLAMA_HOST=$OLLAMA_HOST $SIF ollama"

$OLLAMA serve > "$WORK/logs/ollama-$SLURM_JOB_ID.log" 2>&1 &
SERVE=$!
trap 'kill $SERVE 2>/dev/null' EXIT
for _ in $(seq 90); do curl -sf "http://$OLLAMA_HOST" >/dev/null && break; sleep 2; done
if ! curl -sf "http://$OLLAMA_HOST" >/dev/null; then
  echo "Ollama did not start on $OLLAMA_HOST"; tail -30 "$WORK/logs/ollama-$SLURM_JOB_ID.log"; exit 1
fi
if ! $OLLAMA list | grep -q "^${MODEL} "; then
  echo "model $MODEL is not in $OLLAMA_MODELS; pull it on the login node first"; exit 1
fi

echo "job $SLURM_JOB_ID: $COND, $MODEL, $PARALLEL shards, $(hostname), $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "code: $(git rev-parse --short HEAD) $(git status --porcelain | wc -l | tr -d ' ') uncommitted changes"
START=$(date +%s)
PIDS=()
for k in $(seq 1 "$PARALLEL"); do
  python run_eval.py --condition "$COND" --model "$MODEL" $TASK_ARGS --shard "$k/$PARALLEL" --out "$OUT" \
    2>&1 | grep -E --line-buffered "^task|Error|Traceback" &
  PIDS+=($!)
done
wait "${PIDS[@]}"
echo "ELAPSED_MIN $(( ($(date +%s) - START) / 60 ))"
