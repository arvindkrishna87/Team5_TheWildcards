#!/bin/bash
# P4 nested CV (Coders, slides 24-37). One array task per outer test group (0..4 = A..E).
# Based on the instructor's Presentation4_base_code/nested_cv.sbatch; changes are in DECISIONS.md (D7).
#
# Usage:  sbatch --array=0-4 nested_cv.sbatch <embed_dim> <run_name> <n_trials> [extra nested_cv.py args]
#   full 128 run:  sbatch --array=0-4 nested_cv.sbatch 128 embed128_40trials 40
#   512 baseline:  sbatch --array=0-4 nested_cv.sbatch 512 embed512_40trials 40
# Rerun after a time-limit kill: submit the same command; finished trials are kept.
#SBATCH --account=e32998
#SBATCH --partition=normal
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --job-name=P4_nested_cv
#SBATCH --output=/home/ele0436/STAT390_coder/presentation4/logs/%x_%A_%a.out
#SBATCH --error=/home/ele0436/STAT390_coder/presentation4/logs/%x_%A_%a.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=lucasmcdonough2027@u.northwestern.edu

module purge
module load python-anaconda3/2019.10
eval "$(conda shell.bash hook)"
conda activate /projects/e32998/env
export CUDA_AVAILABLE=false   # CPU route (P3 D9): small model, GPU queue not needed
export OMP_NUM_THREADS=8

echo "Job ID: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}  Start: $(date)  Host: $(hostname)"
P=/home/ele0436/STAT390_coder/presentation4
cd $P/code || exit 1

EMBED_DIM=$1; RUN=$2; NTRIALS=$3; shift 3
FOLDS=(A B C D E)
OUTER=${FOLDS[$SLURM_ARRAY_TASK_ID]}

python3 -u nested_cv.py \
    --outer_fold "$OUTER" \
    --embed_dim "$EMBED_DIM" \
    --groups_npz $P/code/nested_groups.npz \
    --embeddings_dir /projects/e32998/patch_embeddings \
    --labels_csv $P/code/extra_benign_case_grade_match.csv \
    --patches_dir /projects/e32998/patch_images \
    --output_dir $P/runs/$RUN \
    --n_trials "$NTRIALS" \
    --sobol_startup_trials 16 \
    --epochs 30 \
    --batch_size 1 \
    --num_workers 0 \
    --per_slice_cap 500 \
    --max_slices_per_stain 5 \
    --seed 42 \
    "$@"

echo "End time: $(date)"
