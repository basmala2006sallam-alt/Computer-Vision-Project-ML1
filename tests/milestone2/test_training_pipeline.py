
import tempfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import torch

from torch.utils.data import DataLoader, Subset

from src.milestone2.config import ClassificationConfig

from src.milestone2.datasets import ClassificationDataset

from src.milestone2.models import build_efficientnet_b0

from src.milestone2 import train


# ============================================================
# 1. Create small DataLoaders for testing only
# ============================================================

def get_small_loader(
    split,
    batch_size=8,
    num_workers=0,
    seed=42
):

    dataset = ClassificationDataset(split)

    sample_count = 32 if split == "train" else 16

    generator = torch.Generator().manual_seed(seed)

    indices = torch.randperm(
        len(dataset),
        generator=generator
    )[:sample_count].tolist()

    subset = Subset(dataset, indices)

    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=generator
    )


# ============================================================
# 2. Controlled training pipeline test
# ============================================================

def main():

    print("\n========== TRAINING PIPELINE TEST ==========")

    config = ClassificationConfig(
        model_name="efficientnet_b0",
        max_epochs=3,
        patience=1
    )

    train.set_seed(config.seed)

    model = build_efficientnet_b0(
        num_classes=config.num_classes,
        unfreeze_stages=config.unfreeze_stages,
        dropout=config.dropout,
        pretrained=config.pretrained
    )

    original_run_epoch = train.run_epoch

    validation_states = []

    # --------------------------------------------------------
    # Force identical VAL accuracy for early stopping testing
    # --------------------------------------------------------

    def controlled_run_epoch(*args, **kwargs):

        metrics = original_run_epoch(
            *args, **kwargs
        )

        if kwargs.get("optimizer") is None:

            current_model = kwargs["model"]

            validation_states.append({
                name: value.detach().cpu().clone()
                for name, value in
                current_model.state_dict().items()
            })

            print(
                "Actual small-subset VAL accuracy:",
                metrics["accuracy"]
            )

            # Artificial value for testing early stopping only
            metrics["accuracy"] = 0.5

        return metrics

    # --------------------------------------------------------
    # Use temporary folders to avoid polluting real results
    # --------------------------------------------------------

    with tempfile.TemporaryDirectory() as temp_dir:

        temp_root = Path(temp_dir)

        with patch.object(
            train,
            "PROJECT_ROOT",
            temp_root
        ), patch.object(
            train,
            "get_classification_dataloader",
            get_small_loader
        ), patch.object(
            train,
            "run_epoch",
            controlled_run_epoch
        ):

            summary = train.fit(
                model=model,
                config=config,
                run_name="pipeline_test"
            )

        # ====================================================
        # 3. Verify early stopping
        # ====================================================

        assert summary["best_epoch"] == 1

        assert summary["epochs_completed"] == 2

        assert summary["best_val_accuracy"] == 0.5

        print("\nBest epoch verification: PASS")
        print("Early stopping verification: PASS")

        # ====================================================
        # 4. Verify output files
        # ====================================================

        results_dir = (
            temp_root
            / "results"
            / "milestone2"
            / "classification"
            / "pipeline_test"
        )

        for filename in (
            "config.csv",
            "history.csv",
            "summary.csv"
        ):

            assert (results_dir / filename).is_file()

            print(f"{filename}: PASS")

        history = pd.read_csv(
            results_dir / "history.csv"
        )

        assert len(history) == 2

        assert history["epoch"].tolist() == [1, 2]

        print("Training history verification: PASS")

        # ====================================================
        # 5. Verify saved checkpoint
        # ====================================================

        checkpoint_path = Path(
            summary["checkpoint_path"]
        )

        assert checkpoint_path.is_file()

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        assert checkpoint["epoch"] == 1

        assert checkpoint["val_accuracy"] == 0.5

        assert checkpoint["config"]["patience"] == 1

        print("Checkpoint metadata verification: PASS")

        # ====================================================
        # 6. Verify that the BEST weights were saved
        # ====================================================

        saved_state = checkpoint["model_state_dict"]

        first_epoch_state = validation_states[0]

        assert saved_state.keys() == first_epoch_state.keys()

        for name, value in saved_state.items():

            assert torch.equal(
                value,
                first_epoch_state[name]
            ), f"Incorrect saved tensor: {name}"

        print("Best model weights verification: PASS")

        # ====================================================
        # 7. Restore checkpoint into a new model
        # ====================================================

        restored_model = build_efficientnet_b0(
            num_classes=config.num_classes,
            unfreeze_stages=config.unfreeze_stages,
            dropout=config.dropout,
            pretrained=config.pretrained
        )

        restored_model.load_state_dict(
            saved_state,
            strict=True
        )

        restored_model.eval()

        images, labels = next(
            iter(get_small_loader("val"))
        )

        with torch.inference_mode():

            outputs = restored_model(images)

        assert outputs.shape == (len(images), 37)

        assert torch.isfinite(outputs).all().item()

        print("Checkpoint loading: PASS")
        print("Restored model forward pass: PASS")

    print("\nTemporary test files cleaned up.")

    print("\n========================================")
    print("ALL TRAINING PIPELINE TESTS PASSED")
    print("========================================")


if __name__ == "__main__":

    main()
