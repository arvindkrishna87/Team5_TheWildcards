#!/bin/bash
#SBATCH --account=e32998
#SBATCH --partition=normal
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --job-name=P4_STAIN_ANALYSIS
#SBATCH --output=/home/fsu0735/presentation4/logs/%x_%j.out
#SBATCH --error=/home/fsu0735/presentation4/logs/%x_%j.err

set -e

module purge
module load python-anaconda3/2019.10
eval "$(conda shell.bash hook)"
conda activate /projects/e32998/env

cd "$HOME/presentation4"

python -u analyst_choice3/analyze_stains.py
