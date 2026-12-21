
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, Subset

from src.milestone2.semantic_config import (
    SemanticConfig
)

from src.milestone2.semantic_dataset import (
    SemanticSegmentationDataset
)

from src.milestone2.semantic_model import (
    build_semantic_model
)

from src.milestone2.semantic_train import (
    fit_semantic,
    run_semantic_epoch
)


# ============================================================
# 1. Build small datasets for smoke testing
# ============================================================

def create_test_loaders():

    train_dataset = SemanticSegmentationDataset(
        "train"
    )

    val_dataset = SemanticSegmentationDataset(
        "val"
    )

    rng = np.random.default_rng(42)

    train_indices = rng.choice(
        len(train_dataset),
        size=8,
        replace=False
    ).tolist()

    val_indices = rng.choice(
        len(val_dataset),
        size=4,
        replace=False
    ).tolist()

    train_subset = Subset(
        train_dataset,
        train_indices
    )

    val_subset = Subset(
        val_dataset,
        val_indices
    )

    train_loader = DataLoader(
        train_subset,
        batch_size=2,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(42)
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=2,
        shuffle=False,
        num_workers=0
    )

    return train_loader, val_loader


# ============================================================
# 2. Main training pipeline test
# ============================================================

def main():

    print("\n========================================")
    print("SEMANTIC TRAINING PIPELINE SMOKE TEST")
    print("========================================")

    assert torch.cuda.is_available()

    train_loader, val_loader = (
        create_test_loaders()
    )

    config = SemanticConfig(

        batch_size=2,

        max_epochs=2,

        patience=2,

        learning_rate=1e-4,

        weight_decay=1e-4,

        pretrained=True,

        freeze_encoder=False,

        mixed_precision=True,

        seed=42
    )

    run_name = "semantic_smoke_test"

    # --------------------------------------------------------
    # Use temporary results and checkpoints
    # --------------------------------------------------------

    with tempfile.TemporaryDirectory() as temp:

        root = Path(temp)

        summary = fit_semantic(
            config=config,
            run_name=run_name,
            train_loader=train_loader,
            val_loader=val_loader,
            output_root=root
        )

        # ----------------------------------------------------
        # Verify generated files
        # ----------------------------------------------------

        results_dir = (
            root
            / "results"
            / "milestone2"
            / "semantic_segmentation"
            / run_name
        )

        checkpoint_path = Path(
            summary["checkpoint_path"]
        )

        assert checkpoint_path.is_file()

        for filename in [
            "config.csv",
            "history.csv",
            "summary.csv"
        ]:

            assert (
                results_dir / filename
            ).is_file()

        print("\nOutput files verification: PASS")

        # ----------------------------------------------------
        # Verify training history
        # ----------------------------------------------------

        history = pd.read_csv(
            results_dir / "history.csv"
        )

        assert len(history) == 2

        required_columns = [

            "train_loss",

            "val_loss",

            "train_mean_iou",

            "val_mean_iou",

            "val_pet_iou",

            "val_background_iou",

            "val_border_iou",

            "val_pixel_accuracy"
        ]

        for column in required_columns:

            assert column in history.columns

            assert np.isfinite(
                history[column]
            ).all()

        print("Training history verification: PASS")

        # ----------------------------------------------------
        # Verify best checkpoint selection
        # ----------------------------------------------------

        best_row = history.loc[
            history["val_mean_iou"].idxmax()
        ]

        assert summary["best_epoch"] == int(
            best_row["epoch"]
        )

        assert np.isclose(
            summary["best_val_mean_iou"],
            best_row["val_mean_iou"]
        )

        print("Best checkpoint selection: PASS")

        # ----------------------------------------------------
        # Restore saved checkpoint
        # ----------------------------------------------------

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        assert checkpoint["epoch"] == (
            summary["best_epoch"]
        )

        assert np.isclose(
            checkpoint["val_mean_iou"],
            summary["best_val_mean_iou"]
        )

        model = build_semantic_model(

            num_classes=3,

            pretrained=False,

            freeze_encoder=False
        )

        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True
        )

        device = torch.device("cuda")

        model = model.to(device)

        print("Checkpoint restoration: PASS")

        # ----------------------------------------------------
        # Re-evaluate restored model on smoke VAL subset
        # ----------------------------------------------------

        criterion = nn.CrossEntropyLoss()

        restored_results = run_semantic_epoch(

            model=model,

            loader=val_loader,

            criterion=criterion,

            device=device,

            optimizer=None,

            use_amp=True
        )

        expected_pixels = (
            4 * 256 * 256
        )

        assert (
            restored_results["total_pixels"]
            == expected_pixels
        )

        assert np.isclose(

            restored_results["mean_iou"],

            checkpoint["val_mean_iou"],

            atol=1e-5,

            rtol=0
        )

        print("Restored VAL mIoU verification: PASS")

        # ----------------------------------------------------
        # Verify VAL does not modify model weights
        # ----------------------------------------------------

        parameter = next(
            model.segmentation_head.parameters()
        )

        before = parameter.detach().clone()

        run_semantic_epoch(

            model=model,

            loader=val_loader,

            criterion=criterion,

            device=device,

            optimizer=None,

            use_amp=True
        )

        assert torch.equal(
            before,
            parameter.detach()
        )

        print("VAL weight protection: PASS")

        # ----------------------------------------------------
        # Verify confusion matrix
        # ----------------------------------------------------

        matrix = (
            restored_results["confusion_matrix"]
        )

        assert matrix.shape == (3, 3)

        assert matrix.sum().item() == expected_pixels

        print("Confusion matrix verification: PASS")

        print("\nTemporary results verified.")

    # Temporary files are removed automatically.

    print("Temporary results cleaned: PASS")

    print("\n========================================")

    print("ALL SEMANTIC TRAINING PIPELINE TESTS PASSED")

    print("========================================")


if __name__ == "__main__":

    main()
