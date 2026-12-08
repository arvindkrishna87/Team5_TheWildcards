#!/bin/bash
#SBATCH --account=e32998
#SBATCH --partition=long
#SBATCH --time=120:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --array=0-9
#SBATCH --job-name=P4_ANALYST2
#SBATCH --output=/home/dgc2700/STAT390_Presentation4/base_code/logs/%x_%A_%a.out
#SBATCH --error=/home/dgc2700/STAT390_Presentation4/base_code/logs/%x_%A_%a.err

module purge
module load python-anaconda3/2019.10
eval "$(conda shell.bash hook)"
conda activate /projects/e32998/env

cd /home/dgc2700/STAT390_Presentation4/base_code || exit 1

# Outer folds and embedding dimensions
FOLDS=(A B C D E)
DIMS=(512 128)

OUTER=${FOLDS[$((SLURM_ARRAY_TASK_ID % 5))]}
DIM=${DIMS[$((SLURM_ARRAY_TASK_ID / 5))]}

echo "Job ID: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
echo "Start time: $(date)"
echo "Host: $(hostname)"
echo "Outer fold: $OUTER"
echo "Embedding dimension: $DIM"

python3 -u nested_cv.py \
    --outer_fold "$OUTER" \
    --embed_dim "$DIM" \
    --groups_npz nested_groups.npz \
    --embeddings_dir /projects/e32998/patch_embeddings \
    --labels_csv extra_benign_case_grade_match.csv \
    --patches_dir /projects/e32998/patch_images \
    --output_dir "nested_cv_runs_${DIM}" \
    --n_trials 40 \
    --sobol_startup_trials 16 \
    --epochs 30 \
    --batch_size 1 \
    --num_workers 2 \
    --per_slice_cap 500 \
    --max_slices_per_stain 5 \
    --seed 42

STATUS=$?
echo "End time: $(date)"
exit "$STATUS"
