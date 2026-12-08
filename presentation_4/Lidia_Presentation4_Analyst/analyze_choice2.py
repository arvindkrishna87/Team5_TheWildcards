import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score

DIMS = [512, 128]
FOLDS = ["A", "B", "C", "D", "E"]

OUTPUT = Path("analyst_results")
OUTPUT.mkdir(exist_ok=True)

# Find folds completed for both embedding dimensions
matched_folds = []

for fold in FOLDS:
    if all(
        (Path(f"nested_cv_runs_{dim}") / f"outer_{fold}" /
         "predictions.csv").is_file()
        and
        (Path(f"nested_cv_runs_{dim}") / f"outer_{fold}" /
         "best_params.json").is_file()
        for dim in DIMS
    ):
        matched_folds.append(fold)

print("Matched completed folds:", matched_folds)

if not matched_folds:
    print("Waiting for matching outer folds to finish.")
    raise SystemExit(0)

# Load predictions from matching folds
predictions = []

for dim in DIMS:
    for fold in matched_folds:
        path = (
            Path(f"nested_cv_runs_{dim}") /
            f"outer_{fold}" /
            "predictions.csv"
        )

        df = pd.read_csv(path)
        df["embed_dim"] = dim
        df["outer_fold"] = fold

        predictions.append(df)

predictions = pd.concat(predictions, ignore_index=True)

# Verify that both models evaluated identical cases
baseline = predictions[predictions["embed_dim"] == 512]
smaller = predictions[predictions["embed_dim"] == 128]

keys = ["outer_fold", "case_id", "true_label"]

assert not baseline.duplicated("case_id").any()
assert not smaller.duplicated("case_id").any()

assert set(map(tuple, baseline[keys].to_numpy())) == \
       set(map(tuple, smaller[keys].to_numpy())), \
       "The models evaluated different cases."

predictions.to_csv(
    OUTPUT / "all_predictions.csv", index=False
)

# Calculate classification metrics
def calculate_metrics(df):
    y_true = df["true_label"]
    y_pred = df["predicted_label"]

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    return {
        "n_cases": len(df),
        "n_benign": int((y_true == 0).sum()),
        "n_high_grade": int((y_true == 1).sum()),
        "accuracy": accuracy_score(y_true, y_pred),
        "benign_recall": recall_score(
            y_true, y_pred, pos_label=0
        ),
        "high_grade_recall": recall_score(
            y_true, y_pred, pos_label=1
        ),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }

# Pooled performance across completed folds
pooled_rows = []

for dim in DIMS:
    df = predictions[predictions["embed_dim"] == dim]

    pooled_rows.append({
        "embed_dim": dim,
        **calculate_metrics(df)
    })

pooled = pd.DataFrame(pooled_rows)

pooled.to_csv(
    OUTPUT / "pooled_metrics.csv", index=False
)

print("\nPOOLED PERFORMANCE")
print(pooled.to_string(index=False))

# Performance for each outer fold
fold_rows = []

for (dim, fold), df in predictions.groupby(
    ["embed_dim", "outer_fold"]
):
    fold_rows.append({
        "embed_dim": dim,
        "outer_fold": fold,
        **calculate_metrics(df)
    })

fold_metrics = pd.DataFrame(fold_rows)

fold_metrics.to_csv(
    OUTPUT / "fold_metrics.csv", index=False
)

print("\nPERFORMANCE BY OUTER FOLD")
print(fold_metrics.to_string(index=False))

# Match predictions case by case
comparison = baseline.merge(
    smaller,
    on=keys,
    suffixes=("_512", "_128"),
    validate="one_to_one"
)

# Change in probability of high-grade classification
comparison["probability_change"] = (
    comparison["prob_high_grade_128"] -
    comparison["prob_high_grade_512"]
)

comparison["absolute_probability_change"] = (
    comparison["probability_change"].abs()
)

# Determine whether each prediction is correct
correct_512 = (
    comparison["predicted_label_512"] ==
    comparison["true_label"]
)

correct_128 = (
    comparison["predicted_label_128"] ==
    comparison["true_label"]
)

comparison["prediction_outcome"] = np.select(
    [
        correct_512 & correct_128,
        ~correct_512 & correct_128,
        correct_512 & ~correct_128
    ],
    [
        "Both correct",
        "Improved with 128",
        "Worsened with 128"
    ],
    default="Both incorrect"
)

comparison = comparison.sort_values(
    "absolute_probability_change",
    ascending=False
)

comparison.to_csv(
    OUTPUT / "case_comparison.csv", index=False
)

print("\nCASE-BY-CASE OUTCOMES")
print(comparison["prediction_outcome"].value_counts())

print("\nLARGEST PROBABILITY CHANGES")
print(comparison[
    [
        "case_id",
        "outer_fold",
        "true_label",
        "prob_high_grade_512",
        "prob_high_grade_128",
        "probability_change",
        "prediction_outcome"
    ]
].head(10).to_string(index=False))

print("\nAnalysis saved to:", OUTPUT)
