import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nested_cv import load_groups

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

FIGURES.mkdir(exist_ok=True)

FOLDS = ["A", "B", "C", "D", "E"]
STAINS = ["h&e", "melan", "sox10"]
NAMES = ["H&E", "Melan-A", "SOX10"]
COLORS = ["#7955A4", "#D6A34F", "#468E96"]

ATTN_COLS = [f"attention_{s}" for s in STAINS]

plt.rcParams.update({
    "font.size": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save_figure(fig, name):
    fig.tight_layout()
    fig.savefig(
        FIGURES / name,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)


def load_results():

    case_tables = []
    patch_tables = []
    validation_tables = []

    groups = load_groups(
        str(ROOT / "nested_groups.npz")
    )

    for fold in FOLDS:

        folder = RESULTS / f"fold_{fold}"

        cases = pd.read_csv(
            folder / "case_stain_attention.csv"
        )

        patches = pd.read_csv(
            folder / "patch_evidence.csv"
        )

        validation = pd.read_csv(
            folder / "validation_summary.csv"
        )

        expected = set(int(c) for c in groups[fold])

        assert cases["case_id"].is_unique
        assert validation["case_id"].is_unique

        for table in [cases, patches, validation]:
            assert set(table["case_id"]) == expected
            assert (table["fold"] == fold).all()

        case_tables.append(cases)
        patch_tables.append(patches)
        validation_tables.append(validation)

    cases = pd.concat(case_tables, ignore_index=True)
    patches = pd.concat(patch_tables, ignore_index=True)
    validation = pd.concat(
        validation_tables, ignore_index=True
    )

    assert len(cases) == 99
    assert cases["case_id"].is_unique

    assert len(validation) == 99
    assert validation["case_id"].is_unique

    assert (validation["stain_count"] == 3).all()

    assert np.allclose(
        validation["stain_attention_sum"], 1.0
    )

    assert np.allclose(
        validation["effective_attention_sum"], 1.0
    )

    assert (
        validation["reconstruction_error"] < 1e-4
    ).all()

    assert (
        patches.groupby("case_id")["stain"].nunique()
        == 3
    ).all()

    assert not patches.duplicated(
        ["case_id", "stain", "slice_idx", "patch_idx"]
    ).any()

    patch_counts = patches.groupby("case_id").size()

    expected_counts = validation.set_index(
        "case_id"
    )["patch_count"]

    assert (
        patch_counts.sort_index()
        == expected_counts.sort_index()
    ).all()

    assert patches["rank_percentile"].between(0, 1).all()

    assert np.isfinite(
        patches[
            ["effective_attention", "signed_evidence",
             "correct_class_evidence"]
        ].to_numpy()
    ).all()

    cases.to_csv(
        RESULTS / "all_case_attention.csv",
        index=False
    )

    patches.to_csv(
        RESULTS / "all_patch_evidence.csv",
        index=False
    )

    validation.to_csv(
        RESULTS / "all_validation.csv",
        index=False
    )

    return cases, patches, validation


# ==================================================
# OBJECTIVE 1: STAIN ATTENTION DISTRIBUTION
# Professor's slide 44
# ==================================================

def attention_analysis(cases):

    attention = cases[ATTN_COLS].copy()
    attention.columns = NAMES

    assert np.allclose(attention.sum(axis=1), 1.0)

    summary = attention.describe().T

    dominant = attention.eq(
        attention.max(axis=1), axis=0
    )

    dominant_credit = dominant.div(
        dominant.sum(axis=1), axis=0
    )

    summary["dominant_cases"] = dominant_credit.sum()

    summary["dominant_percent"] = (
        100 * summary["dominant_cases"] / len(cases)
    )

    summary.to_csv(
        RESULTS / "stain_attention_summary.csv"
    )

    by_fold = cases.groupby("fold")[ATTN_COLS].mean()
    by_fold.columns = NAMES

    by_fold.to_csv(
        RESULTS / "attention_by_fold.csv"
    )

    by_grade = cases.groupby("true_label")[ATTN_COLS].mean()
    by_grade.columns = NAMES

    by_grade.to_csv(
        RESULTS / "attention_by_grade.csv"
    )

    print("\n=== ATTENTION BY STAIN ===")
    print(summary.round(4).to_string())

    print("\n=== ATTENTION BY FOLD ===")
    print(by_fold.round(4).to_string())

    # Figure 1: Every held-out case.

    ordered = cases.sort_values(
        ["fold", "attention_h&e"],
        ascending=[True, False]
    )

    fig, ax = plt.subplots(figsize=(13, 5))

    bottom = np.zeros(len(ordered))

    for stain, name, color in zip(
        STAINS, NAMES, COLORS
    ):
        values = ordered[f"attention_{stain}"].to_numpy()

        ax.bar(
            np.arange(len(ordered)),
            values,
            bottom=bottom,
            color=color,
            width=1,
            label=name
        )

        bottom += values

    start = 0

    for fold in FOLDS:
        count = (ordered["fold"] == fold).sum()

        ax.text(
            start + (count - 1) / 2,
            1.025,
            f"Fold {fold}",
            ha="center"
        )

        if start > 0:
            ax.axvline(
                start - 0.5,
                color="black",
                linewidth=1
            )

        start += count

    ax.set_ylim(0, 1.08)
    ax.set_xlim(-0.5, len(ordered) - 0.5)
    ax.set_xlabel("99 held-out cases, grouped by fold")
    ax.set_ylabel("Attention share")
    ax.set_title("Stain attention across all cases")
    ax.legend(ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.15))

    save_figure(
        fig, "01_stain_attention_distribution.png"
    )

    # Figure 2: Distribution summary.

    fig, ax = plt.subplots(figsize=(8, 5))

    bp = ax.boxplot(
        [attention[name] for name in NAMES],
        patch_artist=True,
        showmeans=True
    )

    ax.set_xticks([1, 2, 3], NAMES)

    for box, color in zip(bp["boxes"], COLORS):
        box.set_facecolor(color)

    ax.set_ylim(0, 1)
    ax.set_ylabel("Attention share")
    ax.set_title("Distribution of attention by stain")

    save_figure(fig, "02_attention_boxplot.png")

    # Figure 3: Compare independently trained models.

    fig, ax = plt.subplots(figsize=(9, 5))

    by_fold.plot(
        kind="bar",
        ax=ax,
        color=COLORS,
        rot=0
    )

    ax.set_ylim(0, 1)
    ax.set_ylabel("Mean attention share")
    ax.set_xlabel("Outer fold")
    ax.set_title("Stain attention across the five models")

    save_figure(fig, "03_attention_by_fold.png")


# ==================================================
# OBJECTIVE 2: CLASS-SPECIFIC SIGNED EVIDENCE
# Professor's slides 46-47
# ==================================================

def summarize_evidence(data):

    evidence = data["correct_class_evidence"]

    correct = evidence > 0
    incorrect = evidence < 0
    neutral = evidence == 0

    n = len(data)

    correct_total = evidence[correct].sum()
    incorrect_total = -evidence[incorrect].sum()

    return {
        "patch_count": n,
        "correct_count": int(correct.sum()),
        "incorrect_count": int(incorrect.sum()),
        "neutral_count": int(neutral.sum()),
        "correct_percent": 100 * correct.mean(),
        "incorrect_percent": 100 * incorrect.mean(),
        "neutral_percent": 100 * neutral.mean(),
        "correct_total": correct_total,
        "incorrect_total": incorrect_total,
        "correct_per_patch": correct_total / n,
        "incorrect_per_patch": incorrect_total / n,
        "net_correct_evidence": (
            correct_total - incorrect_total
        ),
    }


def evidence_analysis(patches):

    rows = []

    for stain in STAINS:
        data = patches[patches["stain"] == stain]

        rows.append({
            "stain": stain,
            **summarize_evidence(data)
        })

    summary = pd.DataFrame(rows).set_index("stain")

    summary.to_csv(
        RESULTS / "stain_evidence_summary.csv"
    )

    case_rows = []

    for (case_id, stain), data in patches.groupby(
        ["case_id", "stain"]
    ):

        case_rows.append({
            "case_id": case_id,
            "fold": data["fold"].iloc[0],
            "stain": stain,
            "true_label": int(data["true_label"].iloc[0]),
            **summarize_evidence(data)
        })

    per_case = pd.DataFrame(case_rows)

    assert len(per_case) == 99 * 3

    per_case.to_csv(
        RESULTS / "case_stain_evidence.csv",
        index=False
    )

    per_case.groupby("stain")[
        "correct_percent"
    ].describe().to_csv(
        RESULTS / "case_evidence_variation.csv"
    )

    fold_rows = []

    for (fold, stain), data in patches.groupby(
        ["fold", "stain"]
    ):
        fold_rows.append({
            "fold": fold,
            "stain": stain,
            **summarize_evidence(data)
        })

    pd.DataFrame(fold_rows).to_csv(
        RESULTS / "evidence_by_fold.csv",
        index=False
    )

    per_case.groupby(["true_label", "stain"])[
        ["correct_percent",
         "correct_per_patch",
         "incorrect_per_patch"]
    ].mean().to_csv(
        RESULTS / "evidence_by_true_grade.csv"
    )

    per_case.groupby("stain")[
        ["correct_percent",
         "correct_per_patch",
         "incorrect_per_patch"]
    ].mean().to_csv(
        RESULTS / "equal_case_evidence_summary.csv"
    )

    print("\n=== SIGNED EVIDENCE BY STAIN ===")
    print(summary.round(6).to_string())

    # Figure 4: Evidence direction.

    fig, ax = plt.subplots(figsize=(9, 4.5))

    correct = summary.loc[STAINS, "correct_percent"]
    incorrect = summary.loc[STAINS, "incorrect_percent"]
    neutral = summary.loc[STAINS, "neutral_percent"]

    ax.barh(
        NAMES, correct,
        color="#579F7D",
        label="Correct direction"
    )

    ax.barh(
        NAMES, incorrect,
        left=correct,
        color="#C56565",
        label="Incorrect direction"
    )

    ax.barh(
        NAMES, neutral,
        left=correct + incorrect,
        color="#AAAAAA",
        label="Neutral"
    )

    for i, (c, w) in enumerate(zip(correct, incorrect)):
        if c > 8:
            ax.text(
                c / 2, i, f"{c:.1f}%",
                ha="center", va="center",
                color="white", fontweight="bold"
            )

        if w > 8:
            ax.text(
                c + w / 2, i, f"{w:.1f}%",
                ha="center", va="center",
                color="white", fontweight="bold"
            )

    ax.set_xlim(0, 100)
    ax.invert_yaxis()
    ax.set_xlabel("Percentage of evaluated patches")
    ax.set_title("Patch evidence direction by stain")
    ax.legend(
        ncol=3, loc="upper center",
        bbox_to_anchor=(0.5, -0.18)
    )

    save_figure(fig, "04_evidence_direction.png")

    # Figure 5: Case-to-case variation.

    fig, ax = plt.subplots(figsize=(8, 5))

    bp = ax.boxplot(
        [
            per_case.loc[
                per_case["stain"] == s,
                "correct_percent"
            ]
            for s in STAINS
        ],
        patch_artist=True,
        showmeans=True
    )

    ax.set_xticks([1, 2, 3], NAMES)

    for box, color in zip(bp["boxes"], COLORS):
        box.set_facecolor(color)

    ax.set_ylim(0, 100)
    ax.set_ylabel("Patches supporting true class (%)")
    ax.set_title("Case-level variation in evidence direction")

    save_figure(fig, "05_case_evidence_variation.png")

    # Figure 6: Total evidence and evidence per patch.

    fig, axes = plt.subplots(
        1, 2, figsize=(13, 5), sharey=True
    )

    for ax, suffix, title in [
        (axes[0], "total", "Total evidence"),
        (axes[1], "per_patch", "Evidence per patch")
    ]:

        positive = summary.loc[
            STAINS, f"correct_{suffix}"
        ]

        negative = -summary.loc[
            STAINS, f"incorrect_{suffix}"
        ]

        ax.barh(
            NAMES, positive,
            color="#579F7D",
            label="Correct direction"
        )

        ax.barh(
            NAMES, negative,
            color="#C56565",
            label="Incorrect direction"
        )

        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(title)
        ax.set_xlabel("True-class-aligned evidence")

    axes[0].invert_yaxis()

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles, labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.05),
        ncol=2,
        frameon=False
    )

    save_figure(fig, "06_evidence_magnitude.png")

    # Figure 7: Individual case percentages.

    ordered_ids = sorted(per_case["case_id"].unique())

    matrix = per_case.pivot(
        index="case_id",
        columns="stain",
        values="correct_percent"
    ).reindex(
        index=ordered_ids,
        columns=STAINS
    )

    fig, ax = plt.subplots(figsize=(6, 12))

    im = ax.imshow(
        matrix,
        aspect="auto",
        cmap="RdYlGn",
        vmin=0,
        vmax=100
    )

    ax.set_xticks(range(3), NAMES)
    ax.set_yticks(
        range(0, len(matrix), 5),
        matrix.index[::5]
    )

    ax.set_ylabel("Case ID")
    ax.set_title("Correct-direction patches by case")
    fig.colorbar(im, ax=ax, label="Correct direction (%)")

    save_figure(fig, "07_case_evidence_heatmap.png")


# ==================================================
# OBJECTIVE 3: PATCH ATTENTION RANKINGS
# Professor's slide 48
# ==================================================

def ranking_analysis(patches):

    ranked = patches.copy()

    ranked["rank_bin"] = np.minimum(
        (ranked["rank_percentile"] * 10).astype(int),
        9
    )

    ranked["top_decile"] = (
        ranked["rank_percentile"] < 0.10
    )

    summary = ranked.groupby("stain").agg(
        patch_count=("effective_attention", "size"),
        mean_rank=("rank_percentile", "mean"),
        median_rank=("rank_percentile", "median"),
        top_decile_rate=("top_decile", "mean")
    )

    summary["top_decile_rate"] *= 100

    summary.to_csv(
        RESULTS / "stain_ranking_summary.csv"
    )

    ranked.groupby(["fold", "stain"])[
        "rank_percentile"
    ].agg(
        ["size", "mean", "median"]
    ).to_csv(
        RESULTS / "rankings_by_fold.csv"
    )

    ranked.groupby(["case_id", "stain"])[
        "rank_percentile"
    ].agg(
        ["size", "mean", "median"]
    ).to_csv(
        RESULTS / "rankings_by_case.csv"
    )

    counts = pd.crosstab(
        ranked["rank_bin"],
        ranked["stain"]
    ).reindex(
        index=range(10),
        columns=STAINS,
        fill_value=0
    )

    composition = counts.div(
        counts.sum(axis=1).replace(0, np.nan),
        axis=0
    ).fillna(0)

    composition.to_csv(
        RESULTS / "rank_decile_composition.csv"
    )

    # Expected counts account for stain availability
    # separately within each case.

    expected = pd.DataFrame(
        0.0,
        index=range(10),
        columns=STAINS
    )

    for case_id, case in ranked.groupby("case_id"):

        availability = (
            case["stain"]
            .value_counts(normalize=True)
            .reindex(STAINS, fill_value=0)
        )

        bin_sizes = (
            case["rank_bin"]
            .value_counts()
            .reindex(range(10), fill_value=0)
        )

        expected += pd.DataFrame(
            np.outer(bin_sizes, availability),
            index=range(10),
            columns=STAINS
        )

    enrichment = counts.div(
        expected.replace(0, np.nan)
    )

    enrichment.to_csv(
        RESULTS / "rank_decile_enrichment.csv"
    )

    print("\n=== ATTENTION RANKINGS ===")
    print(summary.round(4).to_string())

    print("\n=== TOP DECILE ENRICHMENT ===")
    print(enrichment.iloc[0].round(4).to_string())

    # Figure 8: Stain composition at each rank decile.

    fig, ax = plt.subplots(figsize=(10, 5))

    bottom = np.zeros(10)

    for stain, name, color in zip(
        STAINS, NAMES, COLORS
    ):

        values = composition[stain].to_numpy()

        ax.bar(
            range(10), values,
            bottom=bottom,
            color=color,
            label=name
        )

        bottom += values

    ax.set_xticks(
        range(10),
        [f"{i*10}-{(i+1)*10}%" for i in range(10)],
        rotation=35,
        ha="right"
    )

    ax.set_ylim(0, 1)
    ax.set_ylabel("Stain share of ranked patches")
    ax.set_xlabel("Attention rank: highest to lowest")
    ax.set_title("Stain composition across attention ranks")
    ax.legend(
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.28),
        frameon=False
    )

    save_figure(fig, "08_rank_composition.png")

    # Figure 9: Normalize for patch availability.

    fig, ax = plt.subplots(figsize=(10, 5))

    for stain, name, color in zip(
        STAINS, NAMES, COLORS
    ):
        ax.plot(
            range(10),
            enrichment[stain],
            marker="o",
            color=color,
            label=name
        )

    ax.axhline(
        1,
        color="gray",
        linestyle="--",
        label="Expected from patch availability"
    )

    ax.set_xticks(
        range(10),
        [f"{i*10}-{(i+1)*10}%" for i in range(10)],
        rotation=35,
        ha="right"
    )

    ax.set_ylabel("Observed / expected patch count")
    ax.set_xlabel("Attention rank: highest to lowest")
    ax.set_title("Stain enrichment across attention ranks")
    ax.legend()

    save_figure(fig, "09_rank_enrichment.png")

    # Figure 10: Every evaluated patch in every case.

    case_ids = sorted(ranked["case_id"].unique())

    fig, ax = plt.subplots(figsize=(13, 13))

    for row, case_id in enumerate(case_ids):

        case = ranked[ranked["case_id"] == case_id]

        for stain, color in zip(STAINS, COLORS):

            positions = case.loc[
                case["stain"] == stain,
                "rank_percentile"
            ]

            ax.scatter(
                positions,
                np.full(len(positions), row),
                marker="|",
                s=8,
                color=color,
                linewidths=0.5
            )

    ax.set_xlim(0, 1)
    ax.set_ylim(-1, len(case_ids))
    ax.invert_yaxis()

    ax.set_yticks(
        range(0, len(case_ids), 5),
        case_ids[::5]
    )

    ax.set_xticks(
        [0, 0.25, 0.50, 0.75, 1],
        ["Highest", "25%", "50%", "75%", "Lowest"]
    )

    ax.set_ylabel("Case ID")
    ax.set_xlabel("Normalized attention rank")
    ax.set_title("Patch rankings across all 99 cases")

    for name, color in zip(NAMES, COLORS):
        ax.plot([], [], color=color, label=name)

    ax.legend(
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.04)
    )

    save_figure(fig, "10_all_case_rankings.png")


def main():

    cases, patches, validation = load_results()

    print("\n=== FINAL DATASET VALIDATION ===")

    print("Unique held-out cases:", len(cases))
    print("Total evaluated patches:", len(patches))
    print("Correct predictions:", cases["correct"].sum())
    print("Overall held-out accuracy:", cases["correct"].mean())

    print(
        "Maximum reconstruction error:",
        validation["reconstruction_error"].max()
    )

    print("\nAccuracy by fold:")

    fold_accuracy = cases.groupby("fold")["correct"].agg(
        ["sum", "count", "mean"]
    )

    print(fold_accuracy.to_string())

    fold_accuracy.to_csv(
        RESULTS / "accuracy_by_fold.csv"
    )

    print("\nPatch counts by stain:")
    print(patches["stain"].value_counts().to_string())

    attention_analysis(cases)
    evidence_analysis(patches)
    ranking_analysis(patches)

    print("\nALL ANALYSES COMPLETE")
    print("Results:", RESULTS)
    print("Figures:", FIGURES)


if __name__ == "__main__":
    main()
