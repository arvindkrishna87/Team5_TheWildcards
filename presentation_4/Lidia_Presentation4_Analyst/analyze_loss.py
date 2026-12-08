import json
import optuna
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

DIMS = [512, 128]
FOLDS = ["A", "B", "C", "D", "E"]

OUTPUT = Path("analyst_results")
FIGURES = OUTPUT / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

colors = {512: "#4472C4", 128: "#ED7D31"}

# Retrieve the selected Optuna trial
def load_selected_curves(dim, fold):

    outer_dir = (
        Path(f"nested_cv_runs_{dim}") /
        f"outer_{fold}"
    )

    meta_path = outer_dir / "best_params.json"

    if not meta_path.exists():
        return None

    with open(meta_path) as f:
        meta = json.load(f)

    # Determine which study was selected
    widened = meta["widened"]

    if widened:
        study_dir = outer_dir / "study_widened"
        study_name = f"nested_outer_{fold}_widened"
    else:
        study_dir = outer_dir / "study"
        study_name = f"nested_outer_{fold}"

    db_path = study_dir / "optuna.db"

    if not db_path.exists():
        return None

    # Load the completed Optuna study
    study = optuna.load_study(
        study_name=study_name,
        storage="sqlite:///" + str(db_path.resolve())
    )

    best_trial = study.best_trial

    curve_path = (
        study_dir / "curves" /
        f"trial_{best_trial.number:04d}.npz"
    )

    if not curve_path.exists():
        return None

    # Extract loss curves
    with np.load(curve_path) as stored:

        train_curves = []
        val_curves = []

        for group in FOLDS:

            if f"train_epochs_{group}" in stored:

                train_curves.append(
                    stored[f"train_epochs_{group}"]
                )

                val_curves.append(
                    stored[f"val_epochs_{group}"]
                )

        assert len(train_curves) == 4
        assert len(val_curves) == 4

        mean_train = np.mean(train_curves, axis=0)
        mean_val = stored["mean_curve"].copy()

        selected_epoch = int(
            stored["selected_epochs"][0]
        )

    assert selected_epoch == int(meta["selected_epochs"])

    return {
        "embed_dim": dim,
        "outer_fold": fold,
        "best_trial": best_trial.number,
        "selected_epoch": selected_epoch,
        "train": mean_train,
        "val": mean_val
    }


# Collect matching completed outer folds
results = {}
matched_folds = []

for fold in FOLDS:

    baseline = load_selected_curves(512, fold)
    smaller = load_selected_curves(128, fold)

    if baseline is not None and smaller is not None:

        matched_folds.append(fold)

        results[(512, fold)] = baseline
        results[(128, fold)] = smaller

print("Matched completed loss curves:", matched_folds)

if not matched_folds:
    print("Waiting for matching outer folds to finish.")
    raise SystemExit(0)


# -------------------------------------------------
# Calculate loss statistics
# -------------------------------------------------

summary_rows = []
epoch_rows = []

for (dim, fold), result in results.items():

    train = result["train"]
    val = result["val"]

    selected = result["selected_epoch"]
    idx = selected - 1

    # Losses at the selected epoch
    train_selected = train[idx]
    val_selected = val[idx]

    # Validation fluctuation up to selected epoch
    val_changes = np.diff(val[:selected])

    fluctuation = (
        np.mean(np.abs(val_changes))
        if len(val_changes) > 0 else np.nan
    )

    # Upward validation loss movements
    upward_change = (
        np.maximum(val_changes, 0).mean()
        if len(val_changes) > 0 else np.nan
    )

    summary_rows.append({
        "embed_dim": dim,
        "outer_fold": fold,
        "best_trial": result["best_trial"],
        "selected_epoch": selected,
        "train_loss_selected": train_selected,
        "val_loss_selected": val_selected,
        "loss_gap_selected": val_selected - train_selected,
        "minimum_val_loss": np.min(val),
        "val_fluctuation": fluctuation,
        "val_upward_change": upward_change
    })

    # Save loss for every epoch
    for i, (t, v) in enumerate(zip(train, val)):

        epoch_rows.append({
            "embed_dim": dim,
            "outer_fold": fold,
            "epoch": i + 1,
            "train_loss": t,
            "val_loss": v,
            "selected_epoch": selected
        })


summary = pd.DataFrame(summary_rows)
epochs = pd.DataFrame(epoch_rows)

summary.to_csv(
    OUTPUT / "loss_summary_by_fold.csv",
    index=False
)

epochs.to_csv(
    OUTPUT / "loss_by_epoch.csv",
    index=False
)

# Average statistics across matched outer folds
average = (
    summary.groupby("embed_dim")
    .mean(numeric_only=True)
    .drop(columns=["best_trial"])
    .reset_index()
)

average.to_csv(
    OUTPUT / "average_loss_summary.csv",
    index=False
)

print("\nLOSS SUMMARY BY FOLD")
print(summary.round(4).to_string(index=False))

print("\nAVERAGE LOSS SUMMARY")
print(average.round(4).to_string(index=False))


# -------------------------------------------------
# Figure 5: Loss curves for each outer fold
# -------------------------------------------------

for fold in matched_folds:

    fig, axes = plt.subplots(
        1, 2, figsize=(12, 5)
    )

    for ax, dim in zip(axes, DIMS):

        result = results[(dim, fold)]

        train = result["train"]
        val = result["val"]

        ax.plot(
            np.arange(1, len(train) + 1),
            train,
            label="Mean training loss",
            color="#4472C4",
            linewidth=2
        )

        ax.plot(
            np.arange(1, len(val) + 1),
            val,
            label="Mean validation loss",
            color="#ED7D31",
            linewidth=2
        )

        ax.axvline(
            result["selected_epoch"],
            color="gray",
            linestyle="--",
            label="Selected epoch"
        )

        ax.set_title(f"{dim} dimensions")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend()

    # Use identical y-axis limits for comparison
    ymin = min(ax.get_ylim()[0] for ax in axes)
    ymax = max(ax.get_ylim()[1] for ax in axes)

    for ax in axes:
        ax.set_ylim(ymin, ymax)

    fig.suptitle(
        f"Training and validation loss: Outer fold {fold}"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES / f"loss_comparison_fold_{fold}.png",
        dpi=300
    )

    plt.close()


# -------------------------------------------------
# Figure 6: Selected-epoch loss comparison
# -------------------------------------------------

fig, axes = plt.subplots(
    1, 2, figsize=(12, 5)
)

x = np.arange(len(matched_folds))
width = 0.35

for ax, metric, title in [
    (axes[0], "train_loss_selected", "Training loss"),
    (axes[1], "val_loss_selected", "Validation loss")
]:

    for i, dim in enumerate(DIMS):

        subset = (
            summary[summary["embed_dim"] == dim]
            .set_index("outer_fold")
            .loc[matched_folds]
        )

        bars = ax.bar(
            x + (i - 0.5) * width,
            subset[metric],
            width,
            color=colors[dim],
            label=f"{dim} dimensions"
        )

        ax.bar_label(
            bars, fmt="%.3f",
            padding=3, fontsize=8
        )

    ax.set_xticks(x, matched_folds)
    ax.set_xlabel("Outer fold")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.legend()
    ax.margins(y=0.15)

fig.suptitle("Loss at selected training epoch")

plt.tight_layout()

plt.savefig(
    FIGURES / "selected_epoch_loss.png",
    dpi=300
)

plt.close()


# -------------------------------------------------
# Figure 7: Validation loss fluctuation
# -------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 5))

for i, dim in enumerate(DIMS):

    subset = (
        summary[summary["embed_dim"] == dim]
        .set_index("outer_fold")
        .loc[matched_folds]
    )

    ax.bar(
        x + (i - 0.5) * width,
        subset["val_fluctuation"],
        width,
        color=colors[dim],
        label=f"{dim} dimensions"
    )

ax.set_xticks(x, matched_folds)
ax.set_xlabel("Outer fold")

ax.set_ylabel(
    "Mean absolute epoch-to-epoch change"
)

ax.set_title("Validation loss fluctuation")
ax.legend()

plt.tight_layout()

plt.savefig(
    FIGURES / "validation_fluctuation.png",
    dpi=300
)

plt.close()

print("\nLoss analysis saved to:", OUTPUT)
