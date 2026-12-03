#!/bin/bash
# Independent vs. chained compatibility comparison, validation split.
# See scripts/evaluate_compatibility_chaining_comparison.py. Requires
# models/compatibility_final.pt, models/similarity_final.pt, and
# models/compatibility_chained_head.pt to already exist.
#
# Submit:  sbatch scripts/evaluate_compatibility_chaining_comparison.slurm
# Monitor: squeue -u $USER
# Output:  reports/compatibility_chaining_comparison_<jobid>.out/.err

#SBATCH --job-name=stylematch-chaining-comparison
#SBATCH --account=siads699f26_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=reports/compatibility_chaining_comparison_%j.out
#SBATCH --error=reports/compatibility_chaining_comparison_%j.err

set -euo pipefail

source venv/bin/activate

python3 -c "import torch; assert torch.cuda.is_available(), 'no GPU visible to this job'; print('GPU OK:', torch.cuda.get_device_name(0))"

echo "Chaining comparison evaluation starting: $(date)"
time python3 scripts/evaluate_compatibility_chaining_comparison.py
echo "Chaining comparison evaluation finished: $(date)"
