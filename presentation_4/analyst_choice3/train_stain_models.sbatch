#!/bin/bash
#SBATCH --account=e32998
#SBATCH --partition=normal
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --array=0-4
#SBATCH --job-name=P4_STAIN_TRAIN
#SBATCH --output=/home/fsu0735/presentation4/logs/%x_%A_%a.out
#SBATCH --error=/home/fsu0735/presentation4/logs/%x_%A_%a.err

set -e

module purge
module load python-anaconda3/2019.10
eval "$(conda shell.bash hook)"
conda activate /projects/e32998/env

cd "$HOME/presentation4"

FOLDS=(A B C D E)
OUTER=${FOLDS[$SLURM_ARRAY_TASK_ID]}

echo "Job ID: $SLURM_JOB_ID"
echo "Fold: $OUTER"
echo "Start time: $(date)"

python -u analyst_choice3/train_stain_models.py \
    --fold "$OUTER"

echo "End time: $(date)"
