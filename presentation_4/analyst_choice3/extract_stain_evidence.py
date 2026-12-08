import sys
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nested_cv import (
    load_groups,
    prepare_case_index,
    make_dataset,
    build_model,
)

from models import create_model

from train_stain_models import (
    EMBEDDINGS_DIR,
    PATCHES_DIR,
    LABELS_CSV,
    GROUPS_NPZ,
    FOLDS,
)

STAINS = ("h&e", "melan", "sox10")


@torch.inference_mode()
def extract_case(model, case_data, fold):

    model.eval()

    device = next(model.parameters()).device

    case_id = int(case_data["case_id"])
    true_label = int(case_data["label"].item())

    slices = case_data["stain_slices"]
    paths = case_data["stain_paths"]

    logits, attention = model(
        slices,
        return_attn_weights=True,
    )

    logits = logits.reshape(-1)

    probabilities = torch.softmax(logits, dim=0)
    predicted_label = int(logits.argmax().item())

    assert set(attention["stain_order"]) == set(STAINS), (
        f"Case {case_id} is missing a stain"
    )

    classifier = model.classifier[1]
    weight_diff = classifier.weight[1] - classifier.weight[0]
    bias_diff = float(
        (classifier.bias[1] - classifier.bias[0]).item()
    )

    case_row = {
        "case_id": case_id,
        "fold": fold,
        "true_label": true_label,
        "predicted_label": predicted_label,
        "correct": predicted_label == true_label,
        "prob_high_grade": float(probabilities[1].item()),
    }

    records = []

    for stain_idx, stain in enumerate(
        attention["stain_order"]
    ):

        stain_weight = attention["case_weights"][stain_idx]

        case_row[f"attention_{stain}"] = float(
            stain_weight.item()
        )

        info = attention["stain_weights"][stain]

        for slice_idx, tensor in enumerate(slices[stain]):

            slice_weight = info["slice_weights"][slice_idx]
            patch_weights = info["patch_weights"][slice_idx]

            projections = model.patch_projector(
                tensor.to(device)
            )

            effective_attention = (
                stain_weight * slice_weight * patch_weights
            )

            evidence = (
                effective_attention
                * (projections @ weight_diff)
            )

            patch_paths = paths[stain][slice_idx]

            assert len(patch_paths) == len(evidence)

            for patch_idx, path in enumerate(patch_paths):

                score = float(evidence[patch_idx].item())

                # Positive means evidence toward the TRUE class.
                correct_evidence = (
                    score if true_label == 1 else -score
                )

                records.append({
                    "case_id": case_id,
                    "fold": fold,
                    "true_label": true_label,
                    "predicted_label": predicted_label,
                    "stain": stain,
                    "slice_idx": slice_idx,
                    "patch_idx": patch_idx,
                    "patch_name": Path(path).name,
                    "stain_attention": float(stain_weight.item()),
                    "slice_attention": float(slice_weight.item()),
                    "patch_attention": float(
                        patch_weights[patch_idx].item()
                    ),
                    "effective_attention": float(
                        effective_attention[patch_idx].item()
                    ),
                    "signed_evidence": score,
                    "correct_class_evidence": correct_evidence,
                    "direction": (
                        "correct" if correct_evidence > 0
                        else "incorrect" if correct_evidence < 0
                        else "neutral"
                    ),
                })

    patch_df = pd.DataFrame(records)

    assert len(patch_df) > 0

    # Rank every patch within its case.
    # Tied attention scores receive their average rank.
    patch_df["attention_rank"] = patch_df[
        "effective_attention"
    ].rank(method="average", ascending=False)

    n = len(patch_df)

    patch_df["rank_percentile"] = (
        (patch_df["attention_rank"] - 1) / max(n - 1, 1)
    )

    patch_df = patch_df.sort_values("attention_rank")

    attention_sum = patch_df["effective_attention"].sum()

    stain_sum = sum(
        case_row[f"attention_{s}"] for s in STAINS
    )

    actual_margin = float((logits[1] - logits[0]).item())

    reconstructed_margin = (
        patch_df["signed_evidence"].sum() + bias_diff
    )

    reconstruction_error = abs(
        actual_margin - reconstructed_margin
    )

    assert np.isclose(attention_sum, 1.0, atol=1e-5)
    assert np.isclose(stain_sum, 1.0, atol=1e-5)

    for stain in STAINS:
        observed = patch_df.loc[
            patch_df["stain"] == stain,
            "effective_attention"
        ].sum()

        assert np.isclose(
            observed,
            case_row[f"attention_{stain}"],
            atol=1e-5,
        )

    assert reconstruction_error < 1e-4, (
        f"Evidence reconstruction failed for case {case_id}"
    )

    validation = {
        "case_id": case_id,
        "fold": fold,
        "patch_count": n,
        "stain_count": len(attention["stain_order"]),
        "stain_attention_sum": stain_sum,
        "effective_attention_sum": attention_sum,
        "actual_margin": actual_margin,
        "reconstructed_margin": reconstructed_margin,
        "reconstruction_error": reconstruction_error,
    }

    return case_row, patch_df, validation


def synthetic_test():

    torch.manual_seed(42)

    model = create_model(pooled_dim=1536)
    model.eval()

    sample = {
        "case_id": 999,
        "label": torch.tensor(1),
        "stain_slices": {
            stain: [
                torch.randn(4, 1536),
                torch.randn(6, 1536),
            ]
            for stain in STAINS
        },
        "stain_paths": {
            stain: [
                [f"{stain}_slice0_patch{i}.png" for i in range(4)],
                [f"{stain}_slice1_patch{i}.png" for i in range(6)],
            ]
            for stain in STAINS
        },
    }

    case, patches, validation = extract_case(
        model, sample, "synthetic"
    )

    assert len(patches) == 30

    print("Synthetic test results:")
    print(pd.Series(case))
    print(pd.Series(validation))
    print("SYNTHETIC TEST PASSED")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--fold", choices=FOLDS)
    parser.add_argument("--synthetic-test", action="store_true")

    args = parser.parse_args()

    if args.synthetic_test:
        synthetic_test()
        return

    if args.fold is None:
        parser.error("--fold is required for real extraction")

    fold = args.fold

    torch.set_num_threads(8)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    groups = load_groups(str(GROUPS_NPZ))

    checkpoint_path = (
        ROOT / "checkpoints" / f"fold_{fold}" / "refit.pth"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    assert checkpoint["fold"] == fold

    test_cases = sorted(int(c) for c in groups[fold])

    expected_train = {
        int(c)
        for name, cases in groups.items()
        if name != fold
        for c in cases
    }

    assert set(checkpoint["test_cases"]) == set(test_cases)
    assert set(checkpoint["train_cases"]) == expected_train

    assert not (
        set(checkpoint["train_cases"]) & set(test_cases)
    )

    model = build_model(
        checkpoint["hparams"],
        checkpoint["seed"],
        checkpoint["pooled_dim"],
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    patches, slice_to_class = prepare_case_index(
        str(LABELS_CSV),
        PATCHES_DIR,
    )

    dataset, labels = make_dataset(
        test_cases,
        patches,
        slice_to_class,
        EMBEDDINGS_DIR,
        per_slice_cap=0,
        max_slices_per_stain=None,
        shuffle_patches=False,
    )

    # Explicitly disable evaluation subsampling.
    dataset.per_slice_cap = None
    dataset.max_slices_per_stain = None

    assert len(dataset) == len(test_cases)

    case_rows = []
    patch_tables = []
    validation_rows = []

    for idx in range(len(dataset)):

        case_data = dataset[idx]

        case, patch_df, validation = extract_case(
            model,
            case_data,
            fold,
        )

        case_rows.append(case)
        patch_tables.append(patch_df)
        validation_rows.append(validation)

        print(
            f"Fold {fold} | "
            f"Case {case['case_id']} | "
            f"Patches: {len(patch_df)} | "
            f"Reconstruction error: "
            f"{validation['reconstruction_error']:.8f}"
        )

    case_df = pd.DataFrame(case_rows)
    patch_df = pd.concat(patch_tables, ignore_index=True)
    validation_df = pd.DataFrame(validation_rows)

    assert case_df["case_id"].is_unique
    assert set(case_df["case_id"]) == set(test_cases)

    out = ROOT / "results" / f"fold_{fold}"
    out.mkdir(parents=True, exist_ok=True)

    case_df.to_csv(
        out / "case_stain_attention.csv",
        index=False,
    )

    patch_df.to_csv(
        out / "patch_evidence.csv",
        index=False,
    )

    validation_df.to_csv(
        out / "validation_summary.csv",
        index=False,
    )

    print("Results saved to:", out)
    print("EXTRACTION COMPLETE:", fold)


if __name__ == "__main__":
    main()
