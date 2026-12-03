#!/bin/bash
# Trains the chained compatibility head (see
# scripts/train_compatibility_chained.py). Requires models/similarity_final.pt
# to already exist. Short job -- only a small head trains.
#
# Submit:  sbatch scripts/train_compatibility_chained.slurm
# Monitor: squeue -u $USER
# Output:  reports/compatibility_chained_training_<jobid>.out/.err
#          models/compatibility_chained_head.pt

#SBATCH --job-name=stylematch-compatibility-chained-train
#SBATCH --account=siads699f26_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=reports/compatibility_chained_training_%j.out
#SBATCH --error=reports/compatibility_chained_training_%j.err

set -euo pipefail

source venv/bin/activate

python3 -c "import torch; assert torch.cuda.is_available(), 'no GPU visible to this job'; print('GPU OK:', torch.cuda.get_device_name(0))"

echo "Chained compatibility training starting: $(date)"
time python3 scripts/train_compatibility_chained.py
echo "Chained compatibility training finished: $(date)"
