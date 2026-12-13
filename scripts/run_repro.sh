#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: bash scripts/run_repro.sh WORK_DIR (optional BATCH_SIZE=4)" >&2
    exit 2
fi
work=$(realpath "$1")
cd "$(dirname "${BASH_SOURCE[0]}")/.."
batch=${BATCH_SIZE:-4}
if [[ ! $batch =~ ^[1-9][0-9]*$ ]]; then
    echo "BATCH_SIZE must be a positive integer." >&2
    exit 2
fi
python scripts/prepare_repro_subset.py check "$work"

runs="$work/runs/batch-$batch"
mkdir -p "$runs"
exec 9>"$runs/run.lock"
flock -n 9 || { echo "A run is already using $runs." >&2; exit 1; }
fingerprint=$(sha256sum "$work/subset_manifest.json" | cut -d ' ' -f 1)
if [[ -f "$runs/subset.sha256" && $(cat "$runs/subset.sha256") != "$fingerprint" ]]; then
    echo "The dataset manifest changed. Use a new work directory for a new subset." >&2
    exit 2
fi
printf '%s\n' "$fingerprint" > "$runs/subset.sha256"
export DG360_REPRO_WORK="$work"

python -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"; print(torch.cuda.get_device_name(0), torch.version.cuda)'

run_group() {
    local group=$1 weight=$2 epoch checkpoint
    local dir="$runs/repro_$group"
    local -a resume=()
    if [[ -s "$dir/model_ep_4.pt" ]]; then
        echo "Group $group already completed five epochs."
        return
    fi
    for epoch in 3 2 1 0; do
        checkpoint="$dir/model_ep_$epoch.pt"
        if [[ -s "$checkpoint" ]]; then
            resume=(--resume --ckpt "$checkpoint")
            break
        fi
    done
    SLURM_JOB_ID=repro SLURM_JOB_NAME="$group" PYTHONUNBUFFERED=1 \
        python -m torch.distributed.run --standalone --nproc-per-node=1 main.py \
        --model DriverGaze360 --num-epochs 5 --batch-size "$batch" --lr 1e-4 \
        -T 16 --frame-stride 1 --overlap 8 --img-size 224 1120 \
        --w-kld 1 --w-cc 1 --w-nss 0 --w-mse 0 --w-sal 1 --w-ss "$weight" \
        --num-workers 0 --use-amp --save-dir "$runs" \
        --train-path "$work/subset/dataset/train" --val-path "$work/subset/dataset/val" \
        "${resume[@]}" 2>&1 | tee -a "$runs/$group.log"
}

# Train B first because enabling both heads typically uses more memory.
run_group B 1
run_group A 0
echo "Epoch 5 checkpoints are in $runs/repro_A and $runs/repro_B."
