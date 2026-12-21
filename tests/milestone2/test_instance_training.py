
import gc
import tempfile

from pathlib import Path
from copy import deepcopy
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader, Subset

import src.milestone2.instance_train as training

from src.milestone2.instance_config import (
    InstanceConfig
)

from src.milestone2.instance_dataset import (
    InstanceSegmentationDataset,
    instance_collate_fn
)

from src.milestone2.instance_model import (
    build_instance_model
)

from src.milestone2.instance_validation import (
    predict_instance,
    evaluate_instance
)

from src.milestone2.instance_metrics import (
    METRIC_NAMES
)

from src.milestone2.train import set_seed


# ============================================================
# 1. Create small real datasets.
# ============================================================

def create_test_loaders():

    train_dataset = InstanceSegmentationDataset(

        "train",

        augment=True
    )

    val_dataset = InstanceSegmentationDataset(

        "val",

        augment=False
    )

    empty_indices = np.flatnonzero(

        train_dataset.samples["filename"].to_numpy()

        == "saint_bernard_108.jpg"
    )

    assert len(empty_indices) == 1

    empty_index = int(empty_indices[0])

    train_indices = [

        0,

        1,

        2,

        3,

        empty_index
    ]

    assert len(set(train_indices)) == 5

    val_indices = [0, 100, 200]

    train_loader = DataLoader(

        Subset(

            train_dataset,

            train_indices
        ),

        batch_size=2,

        shuffle=True,

        num_workers=0,

        generator=torch.Generator().manual_seed(42),

        collate_fn=instance_collate_fn
    )

    val_loader = DataLoader(

        Subset(

            val_dataset,

            val_indices
        ),

        batch_size=1,

        shuffle=False,

        num_workers=0,

        collate_fn=instance_collate_fn
    )

    return train_loader, val_loader


# ============================================================
# 2. Verify memory-efficient inference against standard
# torchvision inference using FP32.
# ============================================================

@torch.inference_mode()
def verify_inference_equivalence():

    print("\n========== INFERENCE EQUIVALENCE ==========")

    device = torch.device("cuda")

    dataset = InstanceSegmentationDataset(

        "val",

        augment=False
    )

    image, _ = dataset[0]

    model = build_instance_model(

        pretrained=True,

        trainable_backbone_layers=3,

        min_size=256,

        max_size=384
    ).to(device)

    model.eval()

    standard = model([

        image.to(device)

    ])[0]

    efficient = predict_instance(

        model=model,

        image=image,

        device=device,

        use_amp=False
    )

    assert torch.allclose(

        standard["boxes"],

        efficient["boxes"],

        atol=1e-5,

        rtol=1e-5
    )

    assert torch.equal(

        standard["labels"],

        efficient["labels"]
    )

    assert torch.allclose(

        standard["scores"],

        efficient["scores"],

        atol=1e-6,

        rtol=1e-5
    )

    assert standard["masks"].shape == (

        efficient["masks"].shape
    )

    for index in range(len(standard["labels"])):

        standard_mask = (

            standard["masks"][index, 0]
        )

        efficient_mask = (

            efficient["masks"][index, 0]
        )

        assert torch.allclose(

            standard_mask,

            efficient_mask,

            atol=1e-5,

            rtol=1e-5
        )

        assert torch.equal(

            standard_mask >= 0.5,

            efficient_mask >= 0.5
        )

    print("Boxes equivalence: PASS")

    print("Labels equivalence: PASS")

    print("Scores equivalence: PASS")

    print("Original-resolution masks equivalence: PASS")

    del standard
    del efficient
    del model

    gc.collect()

    torch.cuda.empty_cache()


# ============================================================
# 3. Main training smoke test
# ============================================================

def main():

    torch.set_num_threads(4)

    set_seed(42)

    assert torch.cuda.is_available()

    print("\n========================================")

    print("INSTANCE TRAINING PIPELINE SMOKE TEST")

    print("========================================")

    verify_inference_equivalence()

    train_loader, val_loader = (

        create_test_loaders()
    )

    config = InstanceConfig(

        min_size=256,

        max_size=384,

        trainable_backbone_layers=5,

        learning_rate=1e-4,

        batch_size=2,

        gradient_accumulation_steps=2,

        max_epochs=4,

        patience=1,

        mixed_precision=True,

        seed=42
    )

    # --------------------------------------------------------
    # Force a validation plateau after the first epoch.
    # Actual validation still runs on every epoch.
    # --------------------------------------------------------

    original_evaluate = training.evaluate_instance

    first_val_result = None

    def controlled_evaluation(*args, **kwargs):

        nonlocal first_val_result

        actual = original_evaluate(

            *args,

            **kwargs
        )

        if first_val_result is None:

            first_val_result = deepcopy(actual)

        result = deepcopy(first_val_result)

        result["val_time_s"] = actual["val_time_s"]

        return result

    # --------------------------------------------------------
    # Temporary experiment.
    # --------------------------------------------------------

    with tempfile.TemporaryDirectory() as temp:

        root = Path(temp)

        run_name = "instance_smoke_test"

        with patch.object(

            training,

            "evaluate_instance",

            side_effect=controlled_evaluation
        ):

            summary = training.fit_instance(

                config=config,

                run_name=run_name,

                train_loader=train_loader,

                val_loader=val_loader,

                output_root=root
            )

        # ----------------------------------------------------
        # Verify early stopping.
        # ----------------------------------------------------

        assert summary["epochs_completed"] == 2

        assert summary["best_epoch"] == 1

        print("\nEarly stopping: PASS")

        # ----------------------------------------------------
        # Verify files.
        # ----------------------------------------------------

        results_dir = (

            root

            / "results"

            / "milestone2"

            / "instance_segmentation"

            / run_name
        )

        for name in [

            "config.csv",

            "history.csv",

            "summary.csv"
        ]:

            assert (

                results_dir / name

            ).is_file()

        checkpoint_path = Path(

            summary["checkpoint_path"]
        )

        assert checkpoint_path.is_file()

        print("Output files verification: PASS")

        # ----------------------------------------------------
        # Verify gradient accumulation.
        #
        # 5 images:
        # Micro-batches = [2, 2, 1]
        # Accumulation groups = [4, 1]
        # Expected optimizer updates = 2 per epoch
        # ----------------------------------------------------

        history = pd.read_csv(

            results_dir / "history.csv"
        )

        assert len(history) == 2

        assert (history["train_images"] == 5).all()

        assert (history["train_batches"] == 3).all()

        assert (history["optimizer_updates"] == 2).all()

        assert (

            history["skipped_optimizer_updates"] == 0

        ).all()

        assert summary["total_optimizer_updates"] == 4

        print("Gradient accumulation: PASS")

        print("Final partial accumulation group: PASS")

        print("All training images processed: PASS")

        # ----------------------------------------------------
        # Verify recorded losses and metrics.
        # ----------------------------------------------------

        required_columns = [

            "train_loss",

            "train_loss_classifier",

            "train_loss_box_reg",

            "train_loss_mask",

            "train_loss_objectness",

            "train_loss_rpn_box_reg",

            "val_box_ap50",

            "val_box_ap50_95",

            "val_mask_ap50",

            "val_mask_ap50_95"
        ]

        for name in required_columns:

            assert name in history.columns

            assert np.isfinite(

                history[name]

            ).all()

        print("Training history verification: PASS")

        # ----------------------------------------------------
        # Restore best checkpoint.
        # ----------------------------------------------------

        checkpoint = torch.load(

            checkpoint_path,

            map_location="cpu",

            weights_only=True
        )

        assert checkpoint["epoch"] == 1

        device = torch.device("cuda")

        model = build_instance_model(

            pretrained=False,

            trainable_backbone_layers=5,

            min_size=256,

            max_size=384
        )

        model.load_state_dict(

            checkpoint["model_state_dict"],

            strict=True
        )

        model = model.to(device)

        model.eval()

        print("Best checkpoint restoration: PASS")

        # ----------------------------------------------------
        # Reproduce actual VAL metrics.
        # ----------------------------------------------------

        before = next(

            model.roi_heads.box_predictor.parameters()

        ).detach().clone()

        restored_results = evaluate_instance(

            model=model,

            loader=val_loader,

            device=device,

            use_amp=True
        )

        assert restored_results["number_of_images"] == 3

        for name in METRIC_NAMES:

            saved = checkpoint["val_metrics"][name]

            actual = restored_results[name]

            assert np.isclose(

                saved,

                actual,

                atol=1e-6,

                rtol=0

            ), f"VAL metric mismatch: {name}"

            print(

                f"{name}: "

                f"Saved={saved:.6f} "

                f"Restored={actual:.6f} "

                "PASS"
            )

        after = next(

            model.roi_heads.box_predictor.parameters()
        ).detach()

        assert torch.equal(before, after)

        print("VAL weight protection: PASS")

        print("Restored VAL metrics: PASS")

        del model
        del checkpoint

    assert not root.exists()

    print("Temporary files cleaned: PASS")

    print("\n========================================")

    print("ALL INSTANCE TRAINING PIPELINE TESTS PASSED")

    print("========================================")


if __name__ == "__main__":

    main()
