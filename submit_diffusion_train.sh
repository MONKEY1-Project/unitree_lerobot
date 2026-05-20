#!/bin/bash
#SBATCH --job-name=diffusion_pick_cube         # Job name
#SBATCH --account=es_coros                     # Account name (don't change)
#SBATCH --gpus=rtx_4090:2                      # 2x RTX 4090 (use 1 if quota is tight)
#SBATCH --ntasks=1                             # Single-node training
#SBATCH --cpus-per-task=16                     # DataLoader workers + headroom
#SBATCH --mem-per-cpu=4G                       # 16 × 4G = 64G total
#SBATCH --time=24:00:00                        # 100k steps on small dataset; adjust down if it finishes sooner
#SBATCH --output=diffusion_train_%j.log        # Log file with job ID

echo "$(date) start ${SLURM_JOB_ID}"

# ── Modules ────────────────────────────────────────────────────────────────────
module purge
module load stack/2025-06 gcc/8.5.0

# ── Conda environment ──────────────────────────────────────────────────────────
# Source conda init so `conda activate` works inside the job shell
source "$HOME/anaconda3/etc/profile.d/conda.sh"
conda activate unitree_lerobot

# ── Working directory ──────────────────────────────────────────────────────────
# lerobot_train.py must be launched from inside unitree_lerobot/lerobot/
cd "unitree_lerobot/lerobot"

# ── Training ───────────────────────────────────────────────────────────────────
# Multi-GPU launch via accelerate (wraps torchrun / DistributedDataParallel).
# If you only requested 1 GPU, replace `accelerate launch --num_processes 2` with plain `python`.
echo "Launching diffusion policy training on $(nvidia-smi --query-gpu=name --format=csv,noheader | tr '\n' ' ')"

accelerate launch --num_processes 2 \
    src/lerobot/scripts/lerobot_train.py \
    --dataset.repo_id=user/pick_cube_v4 \
    --policy.type=diffusion \
    --policy.device=cuda \
    --output_dir=./outputs/pick_cube \
    --job_name=diffusion_pick_cube_right \
    --policy.push_to_hub=false

echo "$(date) done ${SLURM_JOB_ID}"
seff "${SLURM_JOB_ID}"