import argparse
import json
import math
import time

import numpy as np
import pandas as pd
import torch

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from PIL import Image

from src.milestone2.datasets import PROJECT_ROOT

from src.milestone2.semantic_dataset import (
    SemanticSegmentationDataset
)

from src.milestone2.instance_dataset import (
    InstanceSegmentationDataset
)

from src.milestone2.semantic_evaluation import (
    load_selected_model as load_semantic_model
)

from src.milestone2.instance_final_evaluation import (
    load_selected_configuration,
    load_selected_model as load_instance_model
)

from src.milestone2.instance_validation import (
    predict_instance
)


# ============================================================
# 1. Comparison protocol
# ============================================================

IMAGE_SIZE = 256

SCORE_THRESHOLD = 0.5

MASK_THRESHOLD = 0.5

SEMANTIC_PET_CLASS = 0

INSTANCE_PET_CLASS = 1

EXPECTED_IMAGES = {
    "val": 736,
    "test": 3669
}

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "milestone2"
    / "segmentation_comparison"
)

FINAL_INSTANCE_DIR = (
    PROJECT_ROOT
    / "results"
    / "milestone2"
    / "instance_segmentation"
    / "instance_final"
)


# ============================================================
# 2. GPU synchronization
# ============================================================

def synchronize(device):

    if device.type == "cuda":

        torch.cuda.synchronize()


# ============================================================
# 3. Resize binary masks
# ============================================================

def resize_binary_mask(mask):

    if isinstance(mask, torch.Tensor):

        mask = mask.detach().cpu().numpy()

    mask = np.asarray(mask, dtype=np.uint8)

    assert mask.ndim == 2

    resized = Image.fromarray(mask).resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        resample=Image.Resampling.NEAREST
    )

    return np.asarray(resized).astype(bool)


# ============================================================
# 4. IoU calculation
# ============================================================

def calculate_iou(prediction, target):

    prediction = np.asarray(
        prediction,
        dtype=bool
    )

    target = np.asarray(
        target,
        dtype=bool
    )

    assert prediction.shape == target.shape

    intersection = int(
        np.logical_and(
            prediction,
            target
        ).sum()
    )

    union = int(
        np.logical_or(
            prediction,
            target
        ).sum()
    )

    # Empty prediction and empty ground truth:
    # IoU is undefined and excluded from image mean.

    iou = (
        intersection / union
        if union > 0
        else float("nan")
    )

    return intersection, union, iou


# ============================================================
# 5. Convert instance masks to binary pet mask
# ============================================================

def combine_instance_masks(
    prediction,
    image_shape
):

    height, width = image_shape

    combined = np.zeros(
        (height, width),
        dtype=bool
    )

    labels = (
        prediction["labels"]
        .detach()
        .cpu()
    )

    scores = (
        prediction["scores"]
        .detach()
        .cpu()
    )

    retained = 0

    for index in range(len(scores)):

        if int(labels[index]) != INSTANCE_PET_CLASS:

            continue

        if float(scores[index]) < SCORE_THRESHOLD:

            continue

        mask = prediction["masks"][index, 0]

        mask = (
            mask.detach()
            .cpu()
            .numpy()
        )

        assert mask.shape == (
            height,
            width
        )

        combined |= (
            mask >= MASK_THRESHOLD
        )

        retained += 1

    return combined, retained


# ============================================================
# 6. Convert instance ground truth to binary mask
# ============================================================

def get_instance_ground_truth(
    target,
    image_shape
):

    height, width = image_shape

    combined = np.zeros(
        (height, width),
        dtype=bool
    )

    labels = target["labels"]

    masks = target["masks"]

    for index in range(len(labels)):

        if int(labels[index]) == INSTANCE_PET_CLASS:

            combined |= (
                masks[index]
                .detach()
                .cpu()
                .numpy()
                .astype(bool)
            )

    return combined


# ============================================================
# 7. Prepare visualization
# ============================================================

def prepare_rgb_image(image):

    image = (
        image.detach()
        .cpu()
        .permute(1, 2, 0)
        .numpy()
    )

    image = np.clip(
        image * 255,
        0,
        255
    ).astype(np.uint8)

    image = Image.fromarray(image)

    image = image.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.BILINEAR
    )

    return np.asarray(image)


def create_overlay(image, mask):

    result = image.astype(
        np.float32
    ).copy()

    color = np.array(
        [20, 184, 166],
        dtype=np.float32
    )

    result[mask] = (
        0.55 * result[mask]
        + 0.45 * color
    )

    return np.clip(
        result,
        0,
        255
    ).astype(np.uint8)


# ============================================================
# 8. Save qualitative comparison figure
# ============================================================

def save_comparison_figure(
    examples,
    output_path
):

    rows = len(examples)

    fig, axes = plt.subplots(
        rows,
        6,
        figsize=(18, 3.3 * rows),
        squeeze=False
    )

    titles = [
        "Original",
        "Ground Truth",
        "Semantic Mask",
        "Instance Mask",
        "Semantic Overlay",
        "Instance Overlay"
    ]

    for row, example in enumerate(examples):

        images = [
            example["image"],
            example["ground_truth"],
            example["semantic_mask"],
            example["instance_mask"],
            create_overlay(
                example["image"],
                example["semantic_mask"]
            ),
            create_overlay(
                example["image"],
                example["instance_mask"]
            )
        ]

        for column, image in enumerate(images):

            ax = axes[row, column]

            if column in [1, 2, 3]:

                ax.imshow(
                    image,
                    cmap="gray",
                    vmin=0,
                    vmax=1
                )

            else:

                ax.imshow(image)

            ax.axis("off")

            if row == 0:

                ax.set_title(
                    titles[column],
                    fontsize=11,
                    fontweight="bold"
                )

        axes[row, 0].text(
            0.5,
            -0.08,
            example["filename"],
            transform=axes[row, 0].transAxes,
            ha="center",
            fontsize=8
        )

        axes[row, 2].text(
            0.5,
            -0.08,
            f"IoU: {example['semantic_iou']:.2%}",
            transform=axes[row, 2].transAxes,
            ha="center",
            fontsize=9
        )

        axes[row, 3].text(
            0.5,
            -0.08,
            f"IoU: {example['instance_iou']:.2%}",
            transform=axes[row, 3].transAxes,
            ha="center",
            fontsize=9
        )

    fig.suptitle(
        "Semantic vs Instance Segmentation",
        fontsize=16,
        fontweight="bold"
    )

    plt.tight_layout()

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 9. Generate metrics comparison chart
# ============================================================

def save_metrics_chart(
    summary,
    output_path
):

    models = [
        "U-Net ResNet34",
        "Mask R-CNN"
    ]

    dataset_iou = [
        summary["semantic_dataset_pet_iou"] * 100,
        summary["instance_dataset_pet_iou"] * 100
    ]

    image_iou = [
        summary["semantic_mean_image_iou"] * 100,
        summary["instance_mean_image_iou"] * 100
    ]

    positions = np.arange(2)

    width = 0.32

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    bars1 = ax.bar(
        positions - width / 2,
        dataset_iou,
        width,
        label="Dataset-level Pet IoU",
        color="#0D9488"
    )

    bars2 = ax.bar(
        positions + width / 2,
        image_iou,
        width,
        label="Mean Per-image Pet IoU",
        color="#64748B"
    )

    ax.bar_label(
        bars1,
        fmt="%.2f%%",
        padding=4
    )

    ax.bar_label(
        bars2,
        fmt="%.2f%%",
        padding=4
    )

    ax.set_xticks(positions)

    ax.set_xticklabels(models)

    ax.set_ylabel("Pet IoU (%)")

    ax.set_ylim(0, 110)

    ax.set_title(
        "Semantic vs Instance Segmentation"
    )

    ax.legend(loc="lower center")

    ax.grid(
        axis="y",
        alpha=0.2
    )

    plt.tight_layout()

    fig.savefig(
        output_path,
        dpi=250,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 10. Run comparison
# ============================================================

@torch.inference_mode()
def run_comparison(split, limit=None):

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 60)

    print(
        "SEMANTIC VS INSTANCE SEGMENTATION"
    )

    print("=" * 60)

    print("Device:", device)

    print("Split:", split.upper())

    print("Comparison resolution: 256 x 256")

    print("Confidence threshold:", SCORE_THRESHOLD)

    print("Mask threshold:", MASK_THRESHOLD)

    # --------------------------------------------------------
    # Load identical splits
    # --------------------------------------------------------

    semantic_dataset = SemanticSegmentationDataset(
        split=split,
        augment=False
    )

    instance_dataset = InstanceSegmentationDataset(
        split=split,
        augment=False,
        image_size=None
    )

    assert len(semantic_dataset) == (
        EXPECTED_IMAGES[split]
    )

    assert len(instance_dataset) == (
        EXPECTED_IMAGES[split]
    )

    semantic_names = (
        semantic_dataset.samples["filename"]
        .astype(str)
        .tolist()
    )

    instance_names = (
        instance_dataset.samples["filename"]
        .astype(str)
        .tolist()
    )

    assert len(set(semantic_names)) == len(
        semantic_names
    )

    assert len(set(instance_names)) == len(
        instance_names
    )

    assert set(semantic_names) == set(
        instance_names
    )

    instance_index = {
        filename: index
        for index, filename in enumerate(
            instance_names
        )
    }

    print("Dataset split verification: PASS")

    print("Filename alignment: PASS")

    # --------------------------------------------------------
    # Load selected trained models
    # --------------------------------------------------------

    (
        semantic_model,
        semantic_checkpoint,
        semantic_selected,
        semantic_checkpoint_path
    ) = load_semantic_model(device)

    selected = load_selected_configuration()

    (
        instance_model,
        instance_config,
        instance_checkpoint_path
    ) = load_instance_model(
        selected,
        device
    )

    semantic_model.eval()

    instance_model.eval()

    semantic_amp = (
        device.type == "cuda"
        and bool(
            semantic_checkpoint["config"].get(
                "mixed_precision",
                True
            )
        )
    )

    instance_amp = (
        device.type == "cuda"
        and bool(
            instance_config.get(
                "mixed_precision",
                True
            )
        )
    )

    total_images = (
        len(semantic_dataset)
        if limit is None
        else min(limit, len(semantic_dataset))
    )

    print("Images to compare:", total_images)

    # --------------------------------------------------------
    # Prepare accumulators
    # --------------------------------------------------------

    records = []

    examples = []

    example_indices = set(
        np.linspace(
            0,
            total_images - 1,
            min(6, total_images),
            dtype=int
        ).tolist()
    )

    semantic_intersection = 0

    semantic_union = 0

    instance_intersection = 0

    instance_union = 0

    empty_ground_truth = 0

    no_instance_detections = 0

    # --------------------------------------------------------
    # GPU warmup
    # --------------------------------------------------------

    warm_semantic, _ = semantic_dataset[0]

    warm_instance, _ = instance_dataset[
        instance_index[semantic_names[0]]
    ]

    for _ in range(3):

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=semantic_amp
        ):

            semantic_model(
                warm_semantic
                .unsqueeze(0)
                .to(device)
            )

        warm_prediction = predict_instance(
            model=instance_model,
            image=warm_instance,
            device=device,
            use_amp=instance_amp
        )

        del warm_prediction

    synchronize(device)

    print("Model warmup: PASS")

    # --------------------------------------------------------
    # Compare matched images
    # --------------------------------------------------------

    for index in range(total_images):

        filename = semantic_names[index]

        semantic_image, semantic_target = (
            semantic_dataset[index]
        )

        instance_image, instance_target = (
            instance_dataset[
                instance_index[filename]
            ]
        )

        height, width = (
            instance_image.shape[-2:]
        )

        # Shared ground truth

        ground_truth = (
            semantic_target.numpy()
            == SEMANTIC_PET_CLASS
        )

        instance_ground_truth = (
            get_instance_ground_truth(
                instance_target,
                (height, width)
            )
        )

        instance_ground_truth = (
            resize_binary_mask(
                instance_ground_truth
            )
        )

        if not np.array_equal(
            ground_truth,
            instance_ground_truth
        ):

            raise RuntimeError(
                f"Ground truth mismatch: {filename}"
            )

        if not ground_truth.any():

            empty_ground_truth += 1

        # ----------------------------------------------------
        # Semantic inference
        # ----------------------------------------------------

        semantic_input = (
            semantic_image
            .unsqueeze(0)
            .to(device)
        )

        synchronize(device)

        start = time.perf_counter()

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=semantic_amp
        ):

            logits = semantic_model(
                semantic_input
            )

        semantic_prediction = (
            logits.argmax(dim=1)[0]
            == SEMANTIC_PET_CLASS
        )

        semantic_prediction = (
            semantic_prediction
            .cpu()
            .numpy()
        )

        synchronize(device)

        semantic_time = (
            time.perf_counter() - start
        ) * 1000

        # ----------------------------------------------------
        # Instance inference
        # ----------------------------------------------------

        synchronize(device)

        start = time.perf_counter()

        prediction = predict_instance(
            model=instance_model,
            image=instance_image,
            device=device,
            use_amp=instance_amp
        )

        (
            instance_prediction,
            detection_count
        ) = combine_instance_masks(
            prediction,
            (height, width)
        )

        instance_prediction = (
            resize_binary_mask(
                instance_prediction
            )
        )

        synchronize(device)

        instance_time = (
            time.perf_counter() - start
        ) * 1000

        if detection_count == 0:

            no_instance_detections += 1

        # ----------------------------------------------------
        # Calculate comparable IoU
        # ----------------------------------------------------

        si, su, semantic_iou = calculate_iou(
            semantic_prediction,
            ground_truth
        )

        ii, iu, instance_iou = calculate_iou(
            instance_prediction,
            ground_truth
        )

        semantic_intersection += si

        semantic_union += su

        instance_intersection += ii

        instance_union += iu

        records.append({
            "filename": filename,
            "semantic_intersection": si,
            "semantic_union": su,
            "semantic_pet_iou": semantic_iou,
            "instance_intersection": ii,
            "instance_union": iu,
            "instance_pet_iou": instance_iou,
            "semantic_pipeline_time_ms": semantic_time,
            "instance_pipeline_time_ms": instance_time,
            "instance_detections": detection_count,
            "empty_ground_truth": (
                not ground_truth.any()
            )
        })

        if index in example_indices:

            examples.append({
                "filename": filename,
                "image": prepare_rgb_image(
                    instance_image
                ),
                "ground_truth": ground_truth,
                "semantic_mask": semantic_prediction,
                "instance_mask": instance_prediction,
                "semantic_iou": semantic_iou,
                "instance_iou": instance_iou
            })

        del prediction

        del logits

        if (
            (index + 1) % 100 == 0
            or index + 1 == total_images
        ):

            print(
                f"Compared: "
                f"{index + 1}/{total_images}",
                flush=True
            )

    # --------------------------------------------------------
    # Final aggregate metrics
    # --------------------------------------------------------

    table = pd.DataFrame(records)

    assert len(table) == total_images

    assert table["filename"].is_unique

    summary = {
        "split": split,
        "number_of_images": total_images,
        "comparison_resolution": IMAGE_SIZE,
        "score_threshold": SCORE_THRESHOLD,
        "mask_threshold": MASK_THRESHOLD,
        "semantic_run": str(
            semantic_selected["run_name"]
        ),
        "instance_run": selected["run_name"],
        "semantic_dataset_pet_iou": (
            semantic_intersection / semantic_union
            if semantic_union > 0
            else float("nan")
        ),
        "instance_dataset_pet_iou": (
            instance_intersection / instance_union
            if instance_union > 0
            else float("nan")
        ),
        "semantic_mean_image_iou": float(
            table["semantic_pet_iou"].mean()
        ),
        "instance_mean_image_iou": float(
            table["instance_pet_iou"].mean()
        ),
        "semantic_pipeline_time_ms": float(
            table["semantic_pipeline_time_ms"].mean()
        ),
        "instance_pipeline_time_ms": float(
            table["instance_pipeline_time_ms"].mean()
        ),
        "semantic_undefined_image_ious": int(
            table["semantic_pet_iou"].isna().sum()
        ),
        "instance_undefined_image_ious": int(
            table["instance_pet_iou"].isna().sum()
        ),
        "empty_ground_truth_images": (
            empty_ground_truth
        ),
        "images_without_instance_detections": (
            no_instance_detections
        ),
        "ground_truth_agreement": 1.0,
        "device": str(device)
    }

    if device.type == "cuda":

        summary["gpu_name"] = (
            torch.cuda.get_device_name(device)
        )

    else:

        summary["gpu_name"] = None

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    directory_name = (
        f"{split}_smoke"
        if limit is not None
        else f"{split}_final"
    )

    output = OUTPUT_DIR / directory_name

    figures_dir = output / "figures"

    figures_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    table.to_csv(
        output / "per_image_comparison.csv",
        index=False
    )

    pd.DataFrame([summary]).to_csv(
        output / "segmentation_comparison.csv",
        index=False
    )

    json_summary = {
        key: (
            None
            if isinstance(value, float)
            and not math.isfinite(value)
            else value
        )
        for key, value in summary.items()
    }

    with open(
        output / "segmentation_comparison.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            json_summary,
            file,
            indent=4,
            allow_nan=False
        )

    save_comparison_figure(
        examples,
        figures_dir / "qualitative_comparison.png"
    )

    save_metrics_chart(
        summary,
        figures_dir / "pet_iou_comparison.png"
    )

    # --------------------------------------------------------
    # Print final results
    # --------------------------------------------------------

    print("\n" + "=" * 60)

    print("FINAL SEGMENTATION COMPARISON")

    print("=" * 60)

    print("Split:", split.upper())

    print("Images:", total_images)

    print("Ground truth agreement: 100%")

    print(
        "Semantic dataset-level Pet IoU: "
        f"{summary['semantic_dataset_pet_iou']:.4%}"
    )

    print(
        "Instance dataset-level Pet IoU: "
        f"{summary['instance_dataset_pet_iou']:.4%}"
    )

    print(
        "Semantic mean image IoU: "
        f"{summary['semantic_mean_image_iou']:.4%}"
    )

    print(
        "Instance mean image IoU: "
        f"{summary['instance_mean_image_iou']:.4%}"
    )

    print(
        "Semantic pipeline time: "
        f"{summary['semantic_pipeline_time_ms']:.2f} ms"
    )

    print(
        "Instance pipeline time: "
        f"{summary['instance_pipeline_time_ms']:.2f} ms"
    )

    print(
        "Empty ground truth images:",
        empty_ground_truth
    )

    print(
        "Images without instance detections:",
        no_instance_detections
    )

    print("Results saved to:", output)

    print("\nCOMPARISON COMPLETED SUCCESSFULLY")


# ============================================================
# 11. Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="val"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    args = parser.parse_args()

    if (
        args.limit is not None
        and args.limit <= 0
    ):

        parser.error(
            "--limit must be greater than zero."
        )

    if args.split == "test":

        if args.limit is not None:

            parser.error(
                "Use VAL for smoke testing."
            )

        if not (
            FINAL_INSTANCE_DIR
            / "test_metrics.csv"
        ).exists():

            raise RuntimeError(
                "Complete final instance TEST "
                "evaluation first."
            )

        smoke_path = (
            OUTPUT_DIR
            / "val_smoke"
            / "segmentation_comparison.csv"
        )

        if not smoke_path.exists():

            raise RuntimeError(
                "Run VAL smoke test first."
            )

        final_path = (
            OUTPUT_DIR
            / "test_final"
            / "segmentation_comparison.csv"
        )

        if final_path.exists():

            raise RuntimeError(
                "Final TEST comparison already exists."
            )

    run_comparison(
        split=args.split,
        limit=args.limit
    )


if __name__ == "__main__":

    main()
