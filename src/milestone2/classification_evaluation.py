
import argparse
import gc
import time

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from src.milestone2.datasets import (
    PROJECT_ROOT,
    NUM_CLASSES,
    get_classification_dataloader
)

from src.milestone2.experiments import MODEL_BUILDERS


# ============================================================
# 1. Final selected models
# ============================================================

SELECTED_RUNS = [

    {
        "name": "EfficientNet-B0",
        "model": "efficientnet_b0",
        "run_name": "efficientnet_b0_trial_04"
    },

    {
        "name": "Swin-Tiny",
        "model": "swin_tiny",
        "run_name": "swin_tiny_trial_02"
    },

    {
        "name": "ConvNeXt-Tiny Before Tuning",
        "model": "convnext_tiny",
        "run_name": "convnext_tiny_trial_04"
    },

    {
        "name": "ConvNeXt-Tiny After Tuning",
        "model": "convnext_tiny",
        "run_name": "convnext_tiny_random_30"
    }
]


CHECKPOINTS_ROOT = (
    PROJECT_ROOT
    / "checkpoints"
    / "milestone2"
    / "classification"
)

TRAINING_RESULTS_ROOT = (
    PROJECT_ROOT
    / "results"
    / "milestone2"
    / "classification"
)

EVALUATION_ROOT = (
    PROJECT_ROOT
    / "results"
    / "milestone2"
    / "classification_evaluation"
)

TEST_BATCH_SIZE = 16

WARMUP_BATCHES = 3


# ============================================================
# 2. Load the saved checkpoint
# ============================================================

def load_model(run, device):

    checkpoint_path = (
        CHECKPOINTS_ROOT
        / run["run_name"]
        / "best_model.pth"
    )

    if not checkpoint_path.is_file():

        raise FileNotFoundError(
            checkpoint_path
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    config = checkpoint["config"]

    if config["model_name"] != run["model"]:

        raise ValueError(
            "Checkpoint model name mismatch"
        )

    # Rebuild the architecture without downloading
    # pretrained weights again.

    model = MODEL_BUILDERS[run["model"]](
        num_classes=int(config["num_classes"]),
        unfreeze_stages="all",
        dropout=float(config["dropout"]),
        pretrained=False
    )

    # Restore the exact trained weights.

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.requires_grad_(False)

    model = model.to(device)

    model.eval()

    return model, checkpoint, checkpoint_path


# ============================================================
# 3. Synchronize GPU
# ============================================================

def synchronize(device):

    if device.type == "cuda":

        torch.cuda.synchronize(device)


# ============================================================
# 4. GPU warm-up
# ============================================================

@torch.inference_mode()
def warmup(model, batch_size, device, use_amp):

    dummy_images = torch.zeros(
        batch_size,
        3,
        224,
        224,
        device=device
    )

    for _ in range(WARMUP_BATCHES):

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp
        ):

            model(dummy_images)

    synchronize(device)


# ============================================================
# 5. Evaluate the model
# ============================================================

@torch.inference_mode()
def evaluate_model(
    model,
    loader,
    device,
    use_amp
):

    all_targets = []

    all_predictions = []

    total_inference_time = 0.0

    for images, labels in loader:

        images = images.to(
            device,
            non_blocking=True
        )

        # Exclude image loading and device transfer
        # from forward-pass inference timing.

        synchronize(device)

        start_time = time.perf_counter()

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp
        ):

            logits = model(images)

        synchronize(device)

        elapsed = (
            time.perf_counter() - start_time
        )

        total_inference_time += elapsed

        if not torch.isfinite(logits).all().item():

            raise RuntimeError(
                "Non-finite model outputs detected"
            )

        predictions = logits.argmax(dim=1)

        all_predictions.extend(
            predictions.cpu().tolist()
        )

        all_targets.extend(
            labels.tolist()
        )

    y_true = np.asarray(all_targets)

    y_pred = np.asarray(all_predictions)

    assert len(y_true) == len(loader.dataset)

    assert len(y_pred) == len(y_true)

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        average="macro",
        zero_division=0
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES))
    )

    assert matrix.sum() == len(y_true)

    metrics = {

        "accuracy": float(accuracy),

        "macro_f1": float(macro_f1),

        "correct_predictions": int(
            (y_true == y_pred).sum()
        ),

        "incorrect_predictions": int(
            (y_true != y_pred).sum()
        ),

        "number_of_images": len(y_true),

        "total_inference_time_s":
            total_inference_time,

        "inference_time_ms_per_image":
            1000 * total_inference_time / len(y_true),

        "inference_images_per_second":
            len(y_true) / total_inference_time
    }

    return metrics, y_true, y_pred, matrix


# ============================================================
# 6. Get breed names in label order
# ============================================================

def get_class_names(dataset):

    classes = (
        dataset.samples[
            ["class_id", "breed"]
        ]
        .drop_duplicates()
        .sort_values("class_id")
    )

    assert classes["class_id"].tolist() == list(
        range(1, NUM_CLASSES + 1)
    )

    return classes["breed"].tolist()


# ============================================================
# 7. Evaluate one selected checkpoint
# ============================================================

def evaluate_run(run, split, device):

    run_name = run["run_name"]

    output_dir = (
        EVALUATION_ROOT
        / split
        / run_name
    )

    summary_path = (
        output_dir / "metrics.csv"
    )

    # Do not repeat a completed evaluation.

    if summary_path.is_file():

        required_files = [
            output_dir / "predictions.csv",
            output_dir / "confusion_matrix.csv",
            output_dir / "per_class_metrics.csv"
        ]

        if not all(
            path.is_file()
            for path in required_files
        ):

            raise RuntimeError(
                f"Incomplete saved evaluation: {run_name}"
            )

        print(
            f"\n{run_name}: already evaluated."
        )

        return pd.read_csv(
            summary_path
        ).iloc[0].to_dict()

    if output_dir.exists():

        raise RuntimeError(
            f"Incomplete evaluation folder: {output_dir}"
        )

    print("\n========================================")
    print("CLASSIFICATION EVALUATION")
    print("========================================")

    print("Model:", run["name"])
    print("Run:", run_name)
    print("Split:", split.upper())

    model, checkpoint, checkpoint_path = load_model(
        run,
        device
    )

    config = checkpoint["config"]

    use_amp = (
        bool(config["mixed_precision"])
        and device.type == "cuda"
    )

    # Use the original training batch size for VAL
    # checkpoint verification.
    #
    # Use a common batch size for fair TEST timing.

    batch_size = (
        int(config["batch_size"])
        if split == "val"
        else TEST_BATCH_SIZE
    )

    loader = get_classification_dataloader(
        split=split,
        batch_size=batch_size,
        num_workers=0,
        seed=int(config["seed"])
    )

    expected_samples = {
        "val": 736,
        "test": 3669
    }

    assert len(loader.dataset) == expected_samples[split]

    class_names = get_class_names(
        loader.dataset
    )

    training_summary = pd.read_csv(
        TRAINING_RESULTS_ROOT
        / run_name
        / "summary.csv"
    ).iloc[0]

    print("Images:", len(loader.dataset))
    print("Batch size:", batch_size)
    print("Device:", device)
    print("Mixed precision:", use_amp)
    print("Checkpoint epoch:", checkpoint["epoch"])

    output_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    warmup(
        model,
        batch_size,
        device,
        use_amp
    )

    metrics, y_true, y_pred, matrix = evaluate_model(
        model,
        loader,
        device,
        use_amp
    )

    # --------------------------------------------------------
    # VAL checkpoint verification
    # --------------------------------------------------------

    saved_val_accuracy = float(
        checkpoint["val_accuracy"]
    )

    matches_checkpoint = None

    if split == "val":

        difference = abs(
            metrics["accuracy"]
            - saved_val_accuracy
        )

        # Allow at most one image difference due to
        # possible numerical variation in inference.

        matches_checkpoint = bool(
            difference <= (1 / len(y_true)) + 1e-9
        )

        print(
            f"Saved VAL accuracy: "
            f"{100 * saved_val_accuracy:.2f}%"
        )

        print(
            f"Checkpoint verification: "
            f"{'PASS' if matches_checkpoint else 'FAIL'}"
        )

    # --------------------------------------------------------
    # Save predictions
    # --------------------------------------------------------

    predictions = pd.DataFrame({

        "filename":
            loader.dataset.samples["filename"].tolist(),

        "true_label": y_true,

        "predicted_label": y_pred,

        "true_breed": [
            class_names[x] for x in y_true
        ],

        "predicted_breed": [
            class_names[x] for x in y_pred
        ],

        "correct": y_true == y_pred
    })

    predictions.to_csv(
        output_dir / "predictions.csv",
        index=False
    )

    # --------------------------------------------------------
    # Save confusion matrix
    # --------------------------------------------------------

    matrix_df = pd.DataFrame(
        matrix,
        index=class_names,
        columns=class_names
    )

    matrix_df.index.name = "Actual"

    matrix_df.to_csv(
        output_dir / "confusion_matrix.csv"
    )

    # --------------------------------------------------------
    # Save per-class metrics
    # --------------------------------------------------------

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).T.to_csv(
        output_dir / "per_class_metrics.csv"
    )

    # --------------------------------------------------------
    # Save final evaluation summary
    # --------------------------------------------------------

    result = {

        "model": run["name"],

        "run_name": run_name,

        "split": split.upper(),

        "best_epoch": int(
            checkpoint["epoch"]
        ),

        "saved_val_accuracy":
            saved_val_accuracy,

        "matches_checkpoint":
            matches_checkpoint,

        "total_parameters": sum(
            p.numel() for p in model.parameters()
        ),

        "trainable_parameters": int(
            training_summary["trainable_parameters"]
        ),

        "checkpoint_size_mib":
            checkpoint_path.stat().st_size / 1024**2,

        "training_time_s": float(
            training_summary["training_time_s"]
        ),

        "batch_size": batch_size,

        "device": str(device),

        "mixed_precision": use_amp,

        **metrics
    }

    pd.DataFrame([result]).to_csv(
        summary_path,
        index=False
    )

    print("\n========== EVALUATION RESULTS ==========")

    print(
        f"{split.upper()} Accuracy: "
        f"{100 * metrics['accuracy']:.2f}%"
    )

    print(
        f"Macro-F1: "
        f"{metrics['macro_f1']:.4f}"
    )

    print(
        "Correct predictions:",
        metrics["correct_predictions"]
    )

    print(
        "Incorrect predictions:",
        metrics["incorrect_predictions"]
    )

    print(
        f"Inference time: "
        f"{metrics['inference_time_ms_per_image']:.3f} "
        "ms/image"
    )

    print(
        f"Checkpoint size: "
        f"{result['checkpoint_size_mib']:.2f} MiB"
    )

    print("Results saved to:", output_dir)

    del model
    del checkpoint
    del loader

    gc.collect()

    if device.type == "cuda":

        torch.cuda.empty_cache()

    return result


# ============================================================
# 8. Verify VAL evaluation before accessing TEST
# ============================================================

def verify_val_completed():

    path = (
        EVALUATION_ROOT
        / "val"
        / "summary.csv"
    )

    if not path.is_file():

        raise RuntimeError(
            "Complete VAL verification before TEST."
        )

    dataframe = pd.read_csv(path)

    expected_runs = {
        run["run_name"] for run in SELECTED_RUNS
    }

    if (
        len(dataframe) != len(SELECTED_RUNS)
        or set(dataframe["run_name"]) != expected_runs
    ):

        raise RuntimeError(
            "VAL results are incomplete."
        )

    passed = (
        dataframe["matches_checkpoint"]
        .astype(str)
        .str.lower()
        .eq("true")
        .all()
    )

    if not passed:

        raise RuntimeError(
            "One or more VAL checkpoint checks failed."
        )


# ============================================================
# 9. Main evaluation
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Final classification evaluation"
    )

    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="val"
    )

    args = parser.parse_args()

    split = args.split

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is required for consistent GPU timing."
        )

    device = torch.device("cuda")

    if split == "test":

        verify_val_completed()

    print("\nGPU:", torch.cuda.get_device_name(0))

    results = []

    for run in SELECTED_RUNS:

        result = evaluate_run(
            run,
            split,
            device
        )

        results.append(result)

    dataframe = pd.DataFrame(results)

    output_dir = EVALUATION_ROOT / split

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    dataframe.to_csv(
        output_dir / "summary.csv",
        index=False
    )

    display = dataframe[[
        "model",
        "accuracy",
        "macro_f1",
        "total_parameters",
        "checkpoint_size_mib",
        "training_time_s",
        "inference_time_ms_per_image"
    ]].copy()

    display["accuracy"] *= 100

    print("\n========================================")
    print("FINAL EVALUATION SUMMARY")
    print("========================================")

    print(
        display.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    if split == "val":

        verify_val_completed()

        print("\nALL VAL CHECKPOINT CHECKS PASSED")

    else:

        print("\nFINAL TEST EVALUATION COMPLETED")

    print("\nResults directory:", output_dir)


if __name__ == "__main__":

    main()
