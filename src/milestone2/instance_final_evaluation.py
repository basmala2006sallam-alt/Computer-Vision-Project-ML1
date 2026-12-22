import argparse
import json
import math
import time
from pathlib import Path

import pandas as pd
import torch

from src.milestone2.datasets import PROJECT_ROOT

from src.milestone2.instance_dataset import (
    get_instance_dataloader
)

from src.milestone2.instance_model import (
    build_instance_model,
    count_instance_parameters
)

from src.milestone2.instance_validation import (
    evaluate_instance
)

from src.milestone2.instance_metrics import (
    METRIC_NAMES
)


# ============================================================
# 1. Paths and final evaluation settings
# ============================================================

RESULTS_ROOT = (
    PROJECT_ROOT
    / "results"
    / "milestone2"
    / "instance_segmentation"
)

CHECKPOINTS_ROOT = (
    PROJECT_ROOT
    / "checkpoints"
    / "milestone2"
    / "instance_segmentation"
)

SELECTION_PATH = (
    RESULTS_ROOT
    / "trial_comparison"
    / "best_instance_configuration.csv"
)

OUTPUT_DIR = RESULTS_ROOT / "instance_final"

EXPECTED_IMAGES = {
    "val": 736,
    "test": 3669
}

EXPECTED_RUN = "maskrcnn_resnet50_fpn_trial_09"

VAL_TOLERANCE = 0.001


# ============================================================
# 2. Load selected configuration
# ============================================================

def load_selected_configuration():

    if not SELECTION_PATH.exists():
        raise FileNotFoundError(SELECTION_PATH)

    table = pd.read_csv(SELECTION_PATH)

    if len(table) != 1:
        raise RuntimeError(
            "Expected exactly one selected configuration."
        )

    selected = table.iloc[0].to_dict()

    if int(selected["trial"]) != 9:
        raise RuntimeError("Unexpected selected trial.")

    if selected["run_name"] != EXPECTED_RUN:
        raise RuntimeError("Unexpected selected run.")

    if int(selected["best_epoch"]) != 11:
        raise RuntimeError("Unexpected best epoch.")

    return selected


# ============================================================
# 3. Restore best model
# ============================================================

def load_selected_model(selected, device):

    checkpoint_path = (
        CHECKPOINTS_ROOT
        / selected["run_name"]
        / "best_model.pth"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    config = checkpoint["config"]

    assert int(checkpoint["epoch"]) == int(
        selected["best_epoch"]
    )

    for key in [
        "min_size",
        "max_size",
        "trainable_backbone_layers"
    ]:
        assert int(config[key]) == int(
            selected[key]
        ), f"Configuration mismatch: {key}"

    assert math.isclose(
        float(config["learning_rate"]),
        float(selected["learning_rate"]),
        rel_tol=1e-8
    )

    assert math.isclose(
        float(checkpoint["val_mask_ap50_95"]),
        float(selected["best_val_mask_ap50_95"]),
        abs_tol=1e-6
    )

    model = build_instance_model(
        num_classes=int(config["num_classes"]),
        pretrained=False,
        trainable_backbone_layers=int(
            config["trainable_backbone_layers"]
        ),
        min_size=int(config["min_size"]),
        max_size=int(config["max_size"])
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model = model.to(device)
    model.eval()

    total_parameters = sum(
        p.numel() for p in model.parameters()
    )

    assert total_parameters == int(
        selected["total_parameters"]
    )

    print("Checkpoint restoration: PASS")
    print("Configuration verification: PASS")
    print("Parameter verification: PASS")

    print(f"Checkpoint epoch: {checkpoint['epoch']}")
    print(f"Total parameters: {total_parameters:,}")

    checkpoint_size = (
        checkpoint_path.stat().st_size / (1024 ** 2)
    )

    print(f"Checkpoint size: {checkpoint_size:.2f} MiB")

    return model, config, checkpoint_path


# ============================================================
# 4. Evaluate a complete split
# ============================================================

def evaluate_split(
    model,
    config,
    split,
    device
):

    loader = get_instance_dataloader(
        split=split,
        batch_size=1,
        num_workers=0,
        seed=int(config.get("seed", 42)),
        image_size=None
    )

    expected_images = EXPECTED_IMAGES[split]

    assert len(loader.dataset) == expected_images

    use_amp = (
        device.type == "cuda"
        and bool(config.get("mixed_precision", True))
    )

    print("\n" + "=" * 50)
    print(f"{split.upper()} EVALUATION")
    print("=" * 50)

    print(f"Images: {expected_images}")
    print("Augmentation: Disabled")
    print("Original image dimensions: Preserved")
    print(f"Mixed precision: {use_amp}")

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    start = time.perf_counter()

    results = evaluate_instance(
        model=model,
        loader=loader,
        device=device,
        use_amp=use_amp,
        verbose=True
    )

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    assert results["number_of_images"] == (
        expected_images
    )

    for name in METRIC_NAMES:

        value = float(results[name])

        if not math.isfinite(value):
            raise RuntimeError(
                f"Non-finite metric: {name}"
            )

        if not 0.0 <= value <= 1.0:
            raise RuntimeError(
                f"Invalid metric: {name}"
            )

    results["split"] = split

    results["evaluation_time_s"] = elapsed

    results["evaluation_time_per_image_ms"] = (
        elapsed / expected_images * 1000
    )

    results["device"] = str(device)

    results["mixed_precision"] = use_amp

    if device.type == "cuda":

        results["gpu_name"] = (
            torch.cuda.get_device_name(device)
        )

        results["peak_gpu_allocated_mib"] = (
            torch.cuda.max_memory_allocated()
            / (1024 ** 2)
        )

        results["peak_gpu_reserved_mib"] = (
            torch.cuda.max_memory_reserved()
            / (1024 ** 2)
        )

    else:

        results["gpu_name"] = None

    print("\n" + "=" * 50)
    print(f"FINAL {split.upper()} RESULTS")
    print("=" * 50)

    for name in METRIC_NAMES:

        print(
            f"{name}: "
            f"{results[name] * 100:.4f}%"
        )

    print(f"Images: {results['number_of_images']}")

    print(
        f"Ground truth objects: "
        f"{results['number_of_gt_objects']}"
    )

    print(
        f"Empty targets: "
        f"{results['empty_gt_images']}"
    )

    print(
        f"Evaluation time: {elapsed:.2f}s"
    )

    return results


# ============================================================
# 5. Verify restored validation metrics
# ============================================================

def verify_validation_results(
    results,
    selected
):

    print("\nVALIDATION REPRODUCIBILITY CHECK")

    for name in METRIC_NAMES:

        original = float(
            selected[f"best_val_{name}"]
        )

        restored = float(results[name])

        difference = abs(original - restored)

        print(
            f"{name}: "
            f"Saved={original * 100:.4f}% | "
            f"Restored={restored * 100:.4f}% | "
            f"Difference={difference * 100:.4f} pp"
        )

        if difference > VAL_TOLERANCE:

            raise RuntimeError(
                f"Validation mismatch for {name}. "
                "Do not evaluate TEST yet."
            )

    print(
        "ALL VALIDATION REPRODUCIBILITY "
        "CHECKS PASSED"
    )


# ============================================================
# 6. Save evaluation results
# ============================================================

def save_results(
    results,
    selected,
    config,
    checkpoint_path
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    split = results["split"]

    record = {
        "model": selected["model"],
        "run_name": selected["run_name"],
        "trial": int(selected["trial"]),
        "best_epoch": int(selected["best_epoch"]),
        "min_size": int(config["min_size"]),
        "max_size": int(config["max_size"]),
        "trainable_backbone_layers": int(
            config["trainable_backbone_layers"]
        ),
        "learning_rate": float(
            config["learning_rate"]
        ),
        "total_parameters": int(
            selected["total_parameters"]
        ),
        "trainable_parameters": int(
            selected["trainable_parameters"]
        ),
        "checkpoint_size_mib": (
            checkpoint_path.stat().st_size
            / (1024 ** 2)
        ),
        "training_time_s": float(
            selected["training_time_s"]
        ),
        **results
    }

    csv_path = (
        OUTPUT_DIR / f"{split}_metrics.csv"
    )

    json_path = (
        OUTPUT_DIR / f"{split}_metrics.json"
    )

    pd.DataFrame([record]).to_csv(
        csv_path,
        index=False
    )

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            record,
            file,
            indent=4,
            default=str
        )

    print(f"\nSaved: {csv_path}")
    print(f"Saved: {json_path}")

    return record


# ============================================================
# 7. Generate final metrics table
# ============================================================

def generate_final_table():

    val_path = OUTPUT_DIR / "val_metrics.csv"

    test_path = OUTPUT_DIR / "test_metrics.csv"

    if not val_path.exists():
        return

    if not test_path.exists():
        return

    table = pd.concat(
        [
            pd.read_csv(val_path),
            pd.read_csv(test_path)
        ],
        ignore_index=True
    )

    columns = [
        "model",
        "run_name",
        "split",
        "best_epoch",
        "number_of_images",
        "box_ap50",
        "box_ap50_95",
        "mask_ap50",
        "mask_ap50_95",
        "evaluation_time_s",
        "total_parameters",
        "checkpoint_size_mib"
    ]

    table = table[columns].copy()

    tables_dir = OUTPUT_DIR / "tables"

    tables_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    table_path = (
        tables_dir
        / "table_2_3_instance_final.csv"
    )

    table.to_csv(
        table_path,
        index=False
    )

    display = table.copy()

    for name in METRIC_NAMES:

        display[name] = (
            display[name] * 100
        ).round(4)

    print("\n" + "=" * 50)
    print("FINAL INSTANCE SEGMENTATION TABLE")
    print("AP metrics displayed as percentages")
    print("=" * 50)

    print(
        display.to_string(index=False)
    )

    print(f"\nTable saved: {table_path}")


# ============================================================
# 8. Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="val"
    )

    args = parser.parse_args()

    print("=" * 50)
    print("FINAL INSTANCE SEGMENTATION EVALUATION")
    print("=" * 50)

    existing_test_files = [
        OUTPUT_DIR / "test_metrics.csv",
        OUTPUT_DIR / "test_metrics.json"
    ]

    if args.split == "test" and any(
        path.exists()
        for path in existing_test_files
    ):

        raise RuntimeError(
            "TEST results already exist. "
            "Review saved results instead of "
            "automatically repeating evaluation."
        )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Device: {device}")

    selected = load_selected_configuration()

    print(f"Selected run: {selected['run_name']}")

    model, config, checkpoint_path = (
        load_selected_model(
            selected,
            device
        )
    )

    if args.split == "test":

        val_path = (
            OUTPUT_DIR / "val_metrics.csv"
        )

        if not val_path.exists():

            raise RuntimeError(
                "Run VAL verification first."
            )

        previous_val = pd.read_csv(
            val_path
        ).iloc[0].to_dict()

        assert previous_val["run_name"] == (
            selected["run_name"]
        )

        assert int(previous_val["number_of_images"]) == 736

        assert int(previous_val["best_epoch"]) == 11

        verify_validation_results(
            previous_val,
            selected
        )

    results = evaluate_split(
        model,
        config,
        args.split,
        device
    )

    if args.split == "val":

        verify_validation_results(
            results,
            selected
        )

    save_results(
        results,
        selected,
        config,
        checkpoint_path
    )

    generate_final_table()

    print("\n" + "=" * 50)

    print(
        f"{args.split.upper()} EVALUATION "
        "COMPLETED SUCCESSFULLY"
    )

    print("=" * 50)


if __name__ == "__main__":

    main()