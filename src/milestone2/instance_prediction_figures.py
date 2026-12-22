import numpy as np
import torch
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.patches import Rectangle

from src.milestone2.datasets import PROJECT_ROOT

from src.milestone2.instance_dataset import (
    InstanceSegmentationDataset
)

from src.milestone2.instance_final_evaluation import (
    load_selected_configuration,
    load_selected_model
)

from src.milestone2.instance_validation import (
    predict_instance
)


# ============================================================
# 1. Settings
# ============================================================

SCORE_THRESHOLD = 0.5

MASK_THRESHOLD = 0.5

NUM_EXAMPLES = 8

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "milestone2"
    / "instance_segmentation"
    / "instance_final"
    / "figures"
)

TEAL = "#0D9488"

GREEN = "#16A34A"

ORANGE = "#F59E0B"


# ============================================================
# 2. Convert image to RGB array
# ============================================================

def image_to_numpy(image):

    return (
        image.detach()
        .cpu()
        .permute(1, 2, 0)
        .numpy()
        .clip(0, 1)
    )


# ============================================================
# 3. Draw bounding box
# ============================================================

def draw_box(ax, box, color, label=None):

    x1, y1, x2, y2 = box

    rectangle = Rectangle(
        (x1, y1),
        x2 - x1,
        y2 - y1,
        linewidth=2,
        edgecolor=color,
        facecolor="none"
    )

    ax.add_patch(rectangle)

    if label is not None:

        ax.text(
            x1,
            max(y1 - 5, 0),
            label,
            color="white",
            fontsize=8,
            bbox={
                "facecolor": color,
                "edgecolor": "none",
                "pad": 2
            }
        )


# ============================================================
# 4. Draw mask overlay
# ============================================================

def draw_mask(ax, mask, color):

    from matplotlib.colors import to_rgb

    overlay = np.zeros(
        (*mask.shape, 4),
        dtype=np.float32
    )

    overlay[..., :3] = to_rgb(color)

    overlay[..., 3] = (
        mask.astype(np.float32) * 0.45
    )

    ax.imshow(overlay)


# ============================================================
# 5. Calculate binary mask IoU
# ============================================================

def calculate_iou(prediction, target):

    intersection = np.logical_and(
        prediction, target
    ).sum()

    union = np.logical_or(
        prediction, target
    ).sum()

    if union == 0:

        return float("nan")

    return float(intersection / union)


# ============================================================
# 6. Visualize one example
# ============================================================

def visualize_example(
    axes,
    image,
    target,
    prediction,
    filename
):

    rgb = image_to_numpy(image)

    height, width = rgb.shape[:2]

    gt_combined = np.zeros(
        (height, width),
        dtype=bool
    )

    pred_combined = np.zeros(
        (height, width),
        dtype=bool
    )

    for ax in axes:

        ax.imshow(rgb)

        ax.axis("off")

    # Original image

    axes[0].set_title(
        filename,
        fontsize=9
    )

    # Ground truth masks and boxes

    for index in range(
        len(target["boxes"])
    ):

        mask = (
            target["masks"][index]
            .cpu()
            .numpy()
            .astype(bool)
        )

        gt_combined |= mask

        draw_mask(
            axes[1],
            mask,
            GREEN
        )

        draw_box(
            axes[1],
            target["boxes"][index]
            .cpu()
            .numpy(),
            GREEN,
            "Ground truth"
        )

    # Predicted masks and boxes

    scores = (
        prediction["scores"]
        .cpu()
        .numpy()
    )

    labels = (
        prediction["labels"]
        .cpu()
        .numpy()
    )

    retained_scores = []

    for index, score in enumerate(scores):

        if labels[index] != 1:

            continue

        if score < SCORE_THRESHOLD:

            continue

        mask = (
            prediction["masks"][index, 0]
            .cpu()
            .numpy()
            >= MASK_THRESHOLD
        )

        assert mask.shape == (
            height, width
        )

        pred_combined |= mask

        retained_scores.append(
            float(score)
        )

        draw_mask(
            axes[2],
            mask,
            TEAL
        )

        draw_box(
            axes[2],
            prediction["boxes"][index]
            .cpu()
            .numpy(),
            TEAL,
            f"Pet: {score:.1%}"
        )

    # Error visualization

    true_positive = (
        gt_combined & pred_combined
    )

    false_positive = (
        ~gt_combined & pred_combined
    )

    false_negative = (
        gt_combined & ~pred_combined
    )

    draw_mask(
        axes[3],
        true_positive,
        GREEN
    )

    draw_mask(
        axes[3],
        false_positive,
        ORANGE
    )

    draw_mask(
        axes[3],
        false_negative,
        "#DC2626"
    )

    iou = calculate_iou(
        pred_combined,
        gt_combined
    )

    axes[3].set_title(
        f"Pet IoU: {iou:.2%}"
        if np.isfinite(iou)
        else "Pet IoU: Undefined",
        fontsize=10
    )

    return {
        "filename": filename,
        "original_height": height,
        "original_width": width,
        "ground_truth_instances": len(
            target["boxes"]
        ),
        "predicted_instances": len(
            retained_scores
        ),
        "maximum_confidence": (
            max(retained_scores)
            if retained_scores
            else None
        ),
        "pet_iou_original_resolution": iou
    }


# ============================================================
# 7. Main
# ============================================================

@torch.inference_mode()
def main():

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 60)

    print("INSTANCE PREDICTION FIGURES")

    print("=" * 60)

    print("Device:", device)

    selected = load_selected_configuration()

    model, config, _ = load_selected_model(
        selected,
        device
    )

    model.eval()

    dataset = InstanceSegmentationDataset(
        split="test",
        augment=False,
        image_size=None
    )

    assert len(dataset) == 3669

    use_amp = (
        device.type == "cuda"
        and bool(
            config.get(
                "mixed_precision",
                True
            )
        )
    )

    # Fixed sample selection.
    # No selection based on prediction quality.

    indices = np.linspace(
        0,
        len(dataset) - 1,
        NUM_EXAMPLES,
        dtype=int
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    records = []

    # Two figures, each containing four examples.

    for group in range(2):

        group_indices = indices[
            group * 4:(group + 1) * 4
        ]

        fig, axes = plt.subplots(
            len(group_indices),
            4,
            figsize=(15, 13),
            squeeze=False
        )

        for row, index in enumerate(
            group_indices
        ):

            image, target = dataset[
                int(index)
            ]

            filename = str(
                dataset.samples.iloc[
                    int(index)
                ]["filename"]
            )

            prediction = predict_instance(
                model=model,
                image=image,
                device=device,
                use_amp=use_amp
            )

            record = visualize_example(
                axes[row],
                image,
                target,
                prediction,
                filename
            )

            records.append(record)

            print(
                f"Generated: {filename}"
            )

            del prediction

        fig.suptitle(
            "Mask R-CNN — Official TEST Examples\n"
            "Original | Ground Truth | "
            "Prediction | Mask Errors",
            fontsize=16,
            fontweight="bold"
        )

        fig.text(
            0.5,
            0.02,
            "Error overlay: Green = True Positive | "
            "Orange = False Positive | "
            "Red = False Negative",
            ha="center",
            fontsize=10
        )

        fig.tight_layout(
            rect=[0, 0.04, 1, 0.94]
        )

        path = (
            OUTPUT_DIR
            / f"instance_predictions_{group + 1}.png"
        )

        fig.savefig(
            path,
            dpi=250,
            bbox_inches="tight"
        )

        plt.close(fig)

        print("Saved:", path)

    pd.DataFrame(records).to_csv(
        OUTPUT_DIR
        / "instance_prediction_examples.csv",
        index=False
    )

    print("\n" + "=" * 60)

    print("ALL INSTANCE PREDICTION FIGURES GENERATED")

    print("Examples:", len(records))

    print("Output:", OUTPUT_DIR)

    print("=" * 60)


if __name__ == "__main__":

    main()