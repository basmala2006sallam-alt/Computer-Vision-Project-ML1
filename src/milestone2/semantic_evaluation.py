
import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from PIL import Image

from src.milestone2.datasets import PROJECT_ROOT

from src.milestone2.semantic_dataset import (
    get_semantic_dataloader,
    CLASS_NAMES
)

from src.milestone2.semantic_model import (
    build_semantic_model,
    count_semantic_parameters
)

from src.milestone2.semantic_metrics import (
    SemanticMetrics
)

from src.milestone2.train import set_seed


# ============================================================
# 1. Settings
# ============================================================

RESULTS_ROOT = (
    PROJECT_ROOT
    / "results"
    / "milestone2"
    / "semantic_segmentation"
)

CHECKPOINTS_ROOT = (
    PROJECT_ROOT
    / "checkpoints"
    / "milestone2"
    / "semantic_segmentation"
)

SELECTION_PATH = (
    RESULTS_ROOT
    / "trial_comparison"
    / "best_semantic_configuration.csv"
)

OUTPUT_ROOT = (
    RESULTS_ROOT / "final_evaluation"
)

EXPECTED_SPLIT_SIZES = {
    "val": 736,
    "test": 3669
}

BATCH_SIZE = 16

IMAGE_SIZE = 256

NUM_CLASSES = 3

WARMUP_BATCHES = 3


# ============================================================
# 2. Load selected model
# ============================================================

def load_selected_model(device):

    selection = pd.read_csv(SELECTION_PATH)

    assert len(selection) == 1

    selected = selection.iloc[0]

    run_name = selected["run_name"]

    checkpoint_path = (
        CHECKPOINTS_ROOT
        / run_name
        / "best_model.pth"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    config = checkpoint["config"]

    assert checkpoint["epoch"] == int(
        selected["best_epoch"]
    )

    assert math.isclose(
        checkpoint["val_mean_iou"],
        float(selected["best_val_mean_iou"]),
        abs_tol=1e-10
    )

    assert config["num_classes"] == NUM_CLASSES

    assert config["image_size"] == IMAGE_SIZE

    # Rebuild architecture without downloading weights.

    model = build_semantic_model(
        num_classes=NUM_CLASSES,
        pretrained=False,
        freeze_encoder=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    counts = count_semantic_parameters(model)

    assert counts["total"] == int(
        selected["total_parameters"]
    )

    model = model.to(device)

    model.requires_grad_(False)

    model.eval()

    print("Selected model:", run_name)

    print("Best epoch:", checkpoint["epoch"])

    print("Learning rate:", config["learning_rate"])

    print("Total parameters:", counts["total"])

    print("Checkpoint restoration: PASS")

    return model, checkpoint, selected, checkpoint_path


# ============================================================
# 3. Warm up GPU
# ============================================================

@torch.inference_mode()
def warmup_gpu(model, device, use_amp):

    dummy = torch.zeros(
        BATCH_SIZE,
        3,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=device
    )

    for _ in range(WARMUP_BATCHES):

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=use_amp
        ):

            model(dummy)

    torch.cuda.synchronize()

    print("GPU warm-up: COMPLETE")


# ============================================================
# 4. Evaluate selected model
# ============================================================

@torch.inference_mode()
def evaluate_split(
    model,
    split,
    device,
    use_amp,
    output_dir
):

    loader = get_semantic_dataloader(
        split=split,
        batch_size=BATCH_SIZE,
        num_workers=0,
        seed=42
    )

    dataset = loader.dataset

    filenames = (
        dataset.samples["filename"].tolist()
    )

    expected_images = EXPECTED_SPLIT_SIZES[split]

    assert len(dataset) == expected_images

    assert len(set(filenames)) == expected_images

    assert dataset.augment is False

    criterion = nn.CrossEntropyLoss()

    metrics = SemanticMetrics(
        num_classes=NUM_CLASSES,
        device=device
    )

    masks_dir = output_dir / "predicted_masks"

    masks_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    total_loss = 0.0

    total_pixels = 0

    total_inference_time = 0.0

    processed_images = 0

    image_results = []

    print(f"\nEvaluating {split.upper()}...")

    print("Images:", expected_images)

    print("Batch size:", BATCH_SIZE)

    for batch_index, (images, targets) in enumerate(loader):

        images = images.to(
            device,
            non_blocking=True
        )

        targets = targets.to(
            device,
            non_blocking=True
        )

        # ----------------------------------------------------
        # Measure GPU forward pass only.
        # ----------------------------------------------------

        torch.cuda.synchronize()

        start = time.perf_counter()

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=use_amp
        ):

            logits = model(images)

        torch.cuda.synchronize()

        inference_time = (
            time.perf_counter() - start
        )

        total_inference_time += inference_time

        # ----------------------------------------------------
        # Verify logits and calculate loss.
        # ----------------------------------------------------

        assert logits.shape == (
            images.shape[0],
            NUM_CLASSES,
            IMAGE_SIZE,
            IMAGE_SIZE
        )

        assert torch.isfinite(logits).all().item()

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=use_amp
        ):

            loss = criterion(logits, targets)

        assert torch.isfinite(loss).item()

        predictions = logits.argmax(dim=1)

        metrics.update(
            predictions,
            targets
        )

        number_of_pixels = targets.numel()

        total_loss += (
            loss.item() * number_of_pixels
        )

        total_pixels += number_of_pixels

        # ----------------------------------------------------
        # Calculate per-image Pet IoU.
        #
        # Pet class = 0.
        # Border pixels are not merged into the pet mask.
        # ----------------------------------------------------

        predicted_pet = predictions == 0

        target_pet = targets == 0

        intersection = (
            predicted_pet & target_pet
        ).sum(dim=(1, 2)).cpu().numpy()

        union = (
            predicted_pet | target_pet
        ).sum(dim=(1, 2)).cpu().numpy()

        predicted_count = predicted_pet.sum(
            dim=(1, 2)
        ).cpu().numpy()

        target_count = target_pet.sum(
            dim=(1, 2)
        ).cpu().numpy()

        predictions_cpu = (
            predictions.cpu().numpy().astype(np.uint8)
        )

        current_batch_size = images.shape[0]

        # ----------------------------------------------------
        # Save predicted masks and per-image results.
        # ----------------------------------------------------

        for index in range(current_batch_size):

            filename = filenames[
                processed_images + index
            ]

            mask_filename = (
                f"{Path(filename).stem}.png"
            )

            # Preserve exact class IDs: 0, 1 and 2.

            Image.fromarray(
                predictions_cpu[index]
            ).save(
                masks_dir / mask_filename
            )

            pet_iou = (
                intersection[index] / union[index]
                if union[index] > 0
                else float("nan")
            )

            image_results.append({

                "filename": filename,

                "predicted_mask": mask_filename,

                "pet_intersection_pixels":
                    int(intersection[index]),

                "pet_union_pixels":
                    int(union[index]),

                "predicted_pet_pixels":
                    int(predicted_count[index]),

                "ground_truth_pet_pixels":
                    int(target_count[index]),

                "pet_iou": pet_iou
            })

        processed_images += current_batch_size

        if (
            (batch_index + 1) % 20 == 0
            or processed_images == expected_images
        ):

            print(
                f"Evaluated "
                f"{processed_images}/{expected_images}"
            )

    # ========================================================
    # 5. Final split metrics
    # ========================================================

    results = metrics.compute()

    assert processed_images == expected_images

    assert total_pixels == (
        expected_images * IMAGE_SIZE ** 2
    )

    assert results["total_pixels"] == total_pixels

    image_dataframe = pd.DataFrame(
        image_results
    )

    assert len(image_dataframe) == expected_images

    assert len(list(masks_dir.glob("*.png"))) == (
        expected_images
    )

    global_pet_iou = (
        image_dataframe["pet_intersection_pixels"].sum()
        / image_dataframe["pet_union_pixels"].sum()
    )

    assert np.isclose(
        global_pet_iou,
        results["pet_iou"],
        atol=1e-10
    )

    results["loss"] = (
        total_loss / total_pixels
    )

    results["number_of_images"] = (
        processed_images
    )

    results["total_inference_time_s"] = (
        total_inference_time
    )

    results["inference_time_ms_per_image"] = (
        1000 * total_inference_time
        / processed_images
    )

    results["inference_images_per_second"] = (
        processed_images
        / total_inference_time
    )

    results["mean_per_image_pet_iou"] = float(
        image_dataframe["pet_iou"].mean()
    )

    results["undefined_per_image_pet_iou_count"] = int(
        image_dataframe["pet_iou"].isna().sum()
    )

    results["ground_truth_empty_pet_masks"] = int(
        (
            image_dataframe["ground_truth_pet_pixels"]
            == 0
        ).sum()
    )

    image_dataframe.to_csv(
        output_dir / "per_image_pet_iou.csv",
        index=False
    )

    matrix = metrics.get_confusion_matrix()

    pd.DataFrame(
        matrix.numpy(),
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    ).to_csv(
        output_dir / "confusion_matrix.csv"
    )

    pd.DataFrame({

        "class_id": [0, 1, 2],

        "class_name": CLASS_NAMES,

        "iou": [

            results["pet_iou"],

            results["background_iou"],

            results["border_iou"]
        ]

    }).to_csv(
        output_dir / "per_class_metrics.csv",
        index=False
    )

    return results


# ============================================================
# 6. Verify VAL checkpoint reproduction
# ============================================================

def verify_validation(results, checkpoint):

    expected = checkpoint["val_metrics"]

    metric_names = [

        "mean_iou",

        "pet_iou",

        "background_iou",

        "border_iou",

        "pixel_accuracy",

        "loss"
    ]

    print("\n========== VAL REPRODUCTION ==========")

    for name in metric_names:

        actual_value = results[name]

        saved_value = expected[name]

        matches = np.isclose(
            actual_value,
            saved_value,
            atol=1e-5,
            rtol=0
        )

        print(
            f"{name}: "
            f"Saved={saved_value:.8f} | "
            f"Actual={actual_value:.8f} | "
            f"{'PASS' if matches else 'FAIL'}"
        )

        if not matches:

            raise RuntimeError(
                f"VAL reproduction mismatch: {name}"
            )

    print("VAL checkpoint reproduction: PASS")


# ============================================================
# 7. Main evaluation
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["val", "test"],
        required=True
    )

    args = parser.parse_args()

    split = args.split

    set_seed(42)

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA GPU is not available."
        )

    device = torch.device("cuda")

    print("\n========================================")

    print("FINAL SEMANTIC SEGMENTATION EVALUATION")

    print("========================================")

    print("Split:", split.upper())

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

    model, checkpoint, selected, checkpoint_path = (
        load_selected_model(device)
    )

    use_amp = bool(
        checkpoint["config"]["mixed_precision"]
    )

    # TEST requires successful VAL reproduction first.

    if split == "test":

        val_summary_path = (
            OUTPUT_ROOT / "val" / "summary.csv"
        )

        if not val_summary_path.is_file():

            raise RuntimeError(
                "Run final VAL evaluation first."
            )

        val_summary = pd.read_csv(
            val_summary_path
        ).iloc[0]

        if not bool(
            val_summary["matches_checkpoint"]
        ):

            raise RuntimeError(
                "VAL checkpoint verification failed."
            )

        assert val_summary["run_name"] == (
            selected["run_name"]
        )

        assert int(val_summary["best_epoch"]) == (
            checkpoint["epoch"]
        )

        assert np.isclose(
            val_summary["mean_iou"],
            checkpoint["val_mean_iou"],
            atol=1e-5,
            rtol=0
        )

    output_dir = OUTPUT_ROOT / split

    # Protect existing official evaluation results.

    if output_dir.exists():

        raise FileExistsError(
            f"Evaluation directory already exists: "
            f"{output_dir}"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    warmup_gpu(
        model,
        device,
        use_amp
    )

    torch.cuda.reset_peak_memory_stats()

    results = evaluate_split(
        model=model,
        split=split,
        device=device,
        use_amp=use_amp,
        output_dir=output_dir
    )

    matches_checkpoint = None

    if split == "val":

        verify_validation(
            results,
            checkpoint
        )

        matches_checkpoint = True

    summary = {

        "model": "unet_resnet34",

        "run_name": selected["run_name"],

        "split": split.upper(),

        "best_epoch": checkpoint["epoch"],

        "learning_rate":
            checkpoint["config"]["learning_rate"],

        "batch_size": BATCH_SIZE,

        "total_parameters":
            int(selected["total_parameters"]),

        "trainable_parameters":
            int(selected["trainable_parameters"]),

        "training_time_s":
            float(selected["training_time_s"]),

        "checkpoint_size_mib":
            checkpoint_path.stat().st_size / 1024**2,

        "mixed_precision": use_amp,

        "matches_checkpoint": matches_checkpoint,

        "peak_gpu_allocated_mib":
            torch.cuda.max_memory_allocated() / 1024**2,

        "timing_scope":
            "GPU forward only; batch-amortized",

        **results
    }

    pd.DataFrame([
        summary
    ]).to_csv(
        output_dir / "summary.csv",
        index=False
    )

    print("\n========================================")

    print(f"FINAL {split.upper()} RESULTS")

    print("========================================")

    for name in [

        "mean_iou",

        "pet_iou",

        "background_iou",

        "border_iou",

        "pixel_accuracy",

        "mean_per_image_pet_iou"
    ]:

        print(
            f"{name}: "
            f"{100 * results[name]:.4f}%"
        )

    print(
        f"Cross Entropy Loss: "
        f"{results['loss']:.6f}"
    )

    print(
        f"Inference time: "
        f"{results['inference_time_ms_per_image']:.4f} "
        f"ms/image"
    )

    print(
        f"Inference throughput: "
        f"{results['inference_images_per_second']:.2f} "
        f"images/sec"
    )

    print(
        "Evaluated images:",
        results["number_of_images"]
    )

    print(
        "Evaluated pixels:",
        results["total_pixels"]
    )

    print(
        "Ground truth empty pet masks:",
        results["ground_truth_empty_pet_masks"]
    )

    print(
        "Undefined per-image Pet IoU:",
        results["undefined_per_image_pet_iou_count"]
    )

    print("\nOutput directory:", output_dir)

    print(
        f"\nFINAL SEMANTIC {split.upper()} "
        f"EVALUATION COMPLETED"
    )


if __name__ == "__main__":

    main()
