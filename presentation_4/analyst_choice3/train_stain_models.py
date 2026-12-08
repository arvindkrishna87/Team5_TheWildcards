import sys
import argparse
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nested_cv import (
    load_groups,
    prepare_case_index,
    infer_pooled_dim,
    make_dataset,
    make_loader,
    class_weights_from_labels,
    refit_model,
    seed_all,
)

EMBEDDINGS_DIR = "/projects/e32998/patch_embeddings"
PATCHES_DIR = "/projects/e32998/patch_images"
LABELS_CSV = ROOT / "extra_benign_case_grade_match.csv"
GROUPS_NPZ = ROOT / "nested_groups.npz"

FOLDS = ["A", "B", "C", "D", "E"]

# Exact values from Presentation 4, slide 45.
SETTINGS = {
    "A": {
        "learning_rate": 1.119e-3,
        "weight_decay": 1.080e-4,
        "classifier_dropout": 0.0111,
        "projector_dropout": 0.0317,
        "entropy_lambda": 0.0,
        "epochs": 8,
    },
    "B": {
        "learning_rate": 4.871e-4,
        "weight_decay": 0.0,
        "classifier_dropout": 0.0735,
        "projector_dropout": 0.1951,
        "entropy_lambda": 0.0,
        "epochs": 11,
    },
    "C": {
        "learning_rate": 7.107e-4,
        "weight_decay": 0.2266,
        "classifier_dropout": 0.3481,
        "projector_dropout": 0.1780,
        "entropy_lambda": 0.0423,
        "epochs": 12,
    },
    "D": {
        "learning_rate": 4.871e-4,
        "weight_decay": 0.0,
        "classifier_dropout": 0.0735,
        "projector_dropout": 0.1951,
        "entropy_lambda": 0.0,
        "epochs": 5,
    },
    "E": {
        "learning_rate": 1.303e-4,
        "weight_decay": 7.089e-3,
        "classifier_dropout": 0.4524,
        "projector_dropout": 0.1215,
        "entropy_lambda": 0.0436,
        "epochs": 8,
    },
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", required=True, choices=FOLDS)
    args = parser.parse_args()

    fold = args.fold
    seed = 42 + FOLDS.index(fold)
    seed_all(seed)

    torch.set_num_threads(8)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Training fold:", fold)
    print("Device:", device)
    print("Seed:", seed)

    groups = load_groups(str(GROUPS_NPZ))

    all_cases = [
        int(case)
        for group in groups.values()
        for case in group
    ]

    assert len(all_cases) == 99
    assert len(set(all_cases)) == 99

    test_cases = sorted(
        int(case) for case in groups[fold]
    )

    train_cases = sorted(
        int(case)
        for name, cases in groups.items()
        if name != fold
        for case in cases
    )

    assert not set(train_cases) & set(test_cases)
    assert len(train_cases) + len(test_cases) == 99

    print("Training cases:", len(train_cases))
    print("Held-out cases:", len(test_cases))

    patches, slice_to_class = prepare_case_index(
        str(LABELS_CSV),
        PATCHES_DIR,
    )

    pooled_dim = infer_pooled_dim(EMBEDDINGS_DIR)

    print("UNI2 input dimension:", pooled_dim)

    train_dataset, train_labels = make_dataset(
        train_cases,
        patches,
        slice_to_class,
        EMBEDDINGS_DIR,
        per_slice_cap=500,
        max_slices_per_stain=5,
        shuffle_patches=True,
    )

    assert len(train_dataset) == len(train_cases)
    assert set(train_labels) == set(train_cases)

    class_weights = class_weights_from_labels(
        train_labels.values()
    )

    print("Class weights:", class_weights)

    train_loader = make_loader(
        train_dataset,
        shuffle=True,
        seed=seed,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    hparams = SETTINGS[fold].copy()
    epochs = hparams.pop("epochs")

    # Slide 45 supplies the starting LR, not a recorded
    # epoch-by-epoch schedule. Use the constant-LR fallback.
    lr_schedule = [hparams["learning_rate"]] * epochs

    print("Hyperparameters:", hparams)
    print("Selected epochs:", epochs)
    print("LR schedule:", lr_schedule)

    model, updates, losses, lrs, snapshots = refit_model(
        hparams=hparams,
        epochs=epochs,
        lr_schedule=lr_schedule,
        train_loader=train_loader,
        class_weights=class_weights,
        device=device,
        pooled_dim=pooled_dim,
        seed=seed,
    )

    del snapshots

    assert len(losses) == epochs

    output_dir = ROOT / "checkpoints" / f"fold_{fold}"
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "fold": fold,
        "model_state_dict": {
            k: v.detach().cpu()
            for k, v in model.state_dict().items()
        },
        "hparams": hparams,
        "selected_epochs": epochs,
        "pooled_dim": pooled_dim,
        "train_cases": train_cases,
        "test_cases": test_cases,
        "train_losses": losses,
        "learning_rates": lrs,
        "seed": seed,
        "per_slice_cap": 500,
        "max_slices_per_stain": 5,
    }

    checkpoint_path = output_dir / "refit.pth"

    torch.save(checkpoint, checkpoint_path)

    print("Checkpoint saved:", checkpoint_path)
    print("TRAINING COMPLETE:", fold)


if __name__ == "__main__":
    main()
