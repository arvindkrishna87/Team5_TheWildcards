#!/bin/bash
#SBATCH --account=e32998
#SBATCH --partition=short
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --job-name=check_duplicates
#SBATCH --output=check_duplicates_%j.out
#SBATCH --error=check_duplicates_%j.err

# Fingerprints every patch PNG (MD5) and reports duplicate patches in every case.
# Read-only: never changes or deletes any patch. Results go to metadata/duplicates/.
# Submit from inside Presentation2_base_code:
#     sbatch check_duplicates.sbatch

module purge
module load python-anaconda3/2019.10
eval "$(conda shell.bash hook)"
conda activate /projects/e32998/env
PY=/projects/e32998/env/bin/python
echo "python: $PY"

cd "$SLURM_SUBMIT_DIR"
echo "running in: $(pwd)"

$PY check_duplicates.py \
    --all \
    --patches metadata/patches_v1.parquet \
    --out metadata/duplicates \
    --workers 8