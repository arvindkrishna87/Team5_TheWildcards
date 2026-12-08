import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

OUTPUT = Path("analyst_results")
FIGURES = OUTPUT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

required = [
    "pooled_metrics.csv",
    "fold_metrics.csv",
    "case_comparison.csv"
]

if not all((OUTPUT / f).exists() for f in required):
    print("Run analyze_choice2.py after matching folds finish.")
    raise SystemExit(0)

pooled = pd.read_csv(OUTPUT / "pooled_metrics.csv")
folds = pd.read_csv(OUTPUT / "fold_metrics.csv")
cases = pd.read_csv(OUTPUT / "case_comparison.csv")

colors = {512: "#4472C4", 128: "#ED7D31"}

n_cases = len(cases)
n_folds = cases["outer_fold"].nunique()

subtitle = f"{n_cases} cases, {n_folds}/5 matched outer folds"

# -------------------------------------------------
# Figure 1: Pooled accuracy and recall
# -------------------------------------------------

metrics = ["accuracy", "benign_recall", "high_grade_recall"]
labels = ["Accuracy", "Benign recall", "High-grade recall"]

x = np.arange(len(metrics))
width = 0.35

fig, ax = plt.subplots(figsize=(9, 6))

for i, dim in enumerate([512, 128]):
    row = pooled[pooled["embed_dim"] == dim].iloc[0]

    values = row[metrics].to_numpy(dtype=float) * 100

    bars = ax.bar(
        x + (i - 0.5) * width,
        values,
        width,
        label=f"{dim} dimensions",
        color=colors[dim]
    )

    ax.bar_label(bars, fmt="%.1f%%", padding=3)

ax.set_xticks(x, labels)
ax.set_ylabel("Performance (%)")
ax.set_ylim(0, 110)
ax.set_title("Pooled classification performance\n" + subtitle)
ax.legend(loc="lower right")

plt.tight_layout()
plt.savefig(FIGURES / "pooled_performance.png", dpi=300)
plt.close()

# -------------------------------------------------
# Figure 2: Confusion matrices
# -------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(10, 5))

for ax, dim in zip(axes, [512, 128]):
    row = pooled[pooled["embed_dim"] == dim].iloc[0]

    matrix = np.array([
        [row["TN"], row["FP"]],
        [row["FN"], row["TP"]]
    ], dtype=int)

    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=n_cases)

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, matrix[i, j],
                ha="center", va="center",
                fontsize=18,
                color="white" if matrix[i, j] > n_cases / 2
                else "black"
            )

    ax.set_xticks([0, 1], ["Benign", "High-grade"])
    ax.set_yticks([0, 1], ["Benign", "High-grade"])

    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"{dim} dimensions")

fig.suptitle("Confusion matrices\n" + subtitle)

plt.tight_layout()
plt.savefig(FIGURES / "confusion_matrices.png", dpi=300)
plt.close()

# -------------------------------------------------
# Figure 3: Case-by-case probability comparison
# -------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 7))

for label, name, color in [
    (0, "True benign", "#4472C4"),
    (1, "True high-grade", "#ED7D31")
]:
    subset = cases[cases["true_label"] == label]

    ax.scatter(
        subset["prob_high_grade_512"],
        subset["prob_high_grade_128"],
        label=name,
        color=color,
        alpha=0.75,
        edgecolors="white",
        s=65
    )

ax.plot([0, 1], [0, 1], "--", color="gray")
ax.axhline(0.5, linestyle=":", color="black")
ax.axvline(0.5, linestyle=":", color="black")

ax.set_xlim(-0.03, 1.03)
ax.set_ylim(-0.03, 1.03)
ax.set_aspect("equal")

ax.set_xlabel("P(High-grade): 512 dimensions")
ax.set_ylabel("P(High-grade): 128 dimensions")
ax.set_title("Case-by-case predicted probabilities\n" + subtitle)
ax.legend()

plt.tight_layout()
plt.savefig(FIGURES / "probability_comparison.png", dpi=300)
plt.close()

# -------------------------------------------------
# Figure 4: Prediction outcome changes
# -------------------------------------------------

order = [
    "Both correct",
    "Improved with 128",
    "Worsened with 128",
    "Both incorrect"
]

counts = (
    cases["prediction_outcome"]
    .value_counts()
    .reindex(order, fill_value=0)
)

fig, ax = plt.subplots(figsize=(9, 5))

bars = ax.barh(
    counts.index,
    counts.values,
    color=["#4472C4", "#59A14F", "#E15759", "#999999"]
)

ax.bar_label(bars, padding=4)
ax.invert_yaxis()
ax.set_xlim(0, max(counts.max() * 1.15, 1))
ax.set_xlabel("Number of cases")
ax.set_title("Changes in classification outcomes\n" + subtitle)

plt.tight_layout()
plt.savefig(FIGURES / "prediction_outcomes.png", dpi=300)
plt.close()

print("Figures saved to:", FIGURES)
