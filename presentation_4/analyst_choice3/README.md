# Presentation 4 — Analyst Choice 3

**Author:** Andres Fonseca  
**Team:** Team5_TheWildcards  
**Course:** STAT 390, Fall 2026

## Objective

Analyze how the hierarchical attention MIL models
use H&E, Melan-A, and SOX10 stains across all 99
held-out cases.

This analysis addresses the three requirements
in Presentation 4, slides 44–48:

1. Stain-level attention distribution.
2. Class-specific signed patch evidence.
3. Patch attention rankings by stain.

## Methodology

Five models were trained using Team 3's provided
outer folds, hyperparameters, and selected epoch
counts.

All 99 cases were evaluated once in their
respective held-out folds.

The model used UNI2 patch embeddings and a
512-dimensional projection.

Training used a maximum of 500 patches per slice
and five slices per stain. Evaluation used all
available indexed patches with valid embeddings,
without these caps.

A constant learning rate was used for each fold
at its specified initial learning rate.

Patches without available embeddings were excluded
using the instructor's dataset implementation.

## Signed Evidence

Effective patch attention is calculated as:

a_i = stain_attention * slice_attention * patch_attention

Signed evidence is calculated as:

E_i = a_i * (W_1 - W_0)^T h_i

Positive evidence supports high-grade classification.
Negative evidence supports benign classification.

Evidence signs were aligned with the true class
to distinguish correct and incorrect directions.

The sum of signed patch evidence plus the classifier
bias difference reconstructs the model's logit margin.

Correct and incorrect evidence magnitudes were
aggregated separately by stain and normalized by
the total evaluated patch count of each stain.

## Patch Rankings

All evaluated patches were ranked within each case
by effective attention, from highest to lowest.

Rank percentiles were calculated to compare cases
with different patch counts.

Stain enrichment compares observed patch counts
within rank intervals with expected counts based
on each case's stain availability.

## Results

- Held-out cases: 99
- Evaluated patches: 84,054
- Correct predictions: 95/99 (95.96%)
- Maximum logit reconstruction error: 1.18e-6

| Measurement | H&E | Melan-A | SOX10 |
|---|---:|---:|---:|
| Mean attention | 71.97% | 19.66% | 8.38% |
| Dominant cases | 83 | 15 | 1 |
| Correct-direction patches | 70.71% | 59.69% | 54.02% |
| Correct evidence per patch | 0.011128 | 0.006173 | 0.002830 |
| Top-decile enrichment | 1.48 | 0.74 | 0.29 |

H&E receives the highest mean attention in all five
models and provides the strongest overall correct
evidence per patch.

However, Melan-A and SOX10 have higher mean
case-level percentages of correct-direction patches
in benign cases than H&E.

## Reproduction

Run from the root of Presentation4_base_code
with the analyst_choice3 directory added.

Activate the shared QUEST environment:

    module load python-anaconda3/2019.10
    eval "$(conda shell.bash hook)"
    conda activate /projects/e32998/env

Submit training:

    sbatch analyst_choice3/train_stain_models.sbatch

After training completes, submit extraction:

    sbatch analyst_choice3/extract_stain_evidence.sbatch

After extraction completes, submit analysis:

    sbatch analyst_choice3/analyze_stains.sbatch

The extraction implementation can also be tested
using synthetic data:

    python analyst_choice3/extract_stain_evidence.py --synthetic-test

## Limitations

The results describe how the fitted models allocate
attention and evidence.

They do not establish causal stain importance or
demonstrate that removing a stain would improve
or preserve classification accuracy.

This analysis is not an exact reproduction of
Team 3's original training implementation.

Excluded embeddings and differences between training
and evaluation sampling should be considered when
interpreting the results.

## Workspace Configuration

The submitted Slurm scripts reference the author's
personal QUEST workspace at /home/fsu0735/presentation4.

Other users should update the working directory,
log output paths, and environment paths as necessary
before reproducing the analysis.
