
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from src.milestone2.datasets import (
    PROJECT_ROOT,
    IMAGENET_MEAN,
    IMAGENET_STD,
    load_split
)

from src.milestone2.semantic_dataset import (
    SemanticSegmentationDataset,
    CLASS_NAMES
)


# ============================================================
# 1. Output directory
# ============================================================

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "milestone2"
    / "semantic_segmentation"
    / "dataset_verification"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

WARNING_PATH = OUTPUT_DIR / "masks_without_pet.csv"


# ============================================================
# 2. Verify dataset splits
# ============================================================

def verify_splits():

    train = load_split("train")
    val = load_split("val")
    test = load_split("test")

    train_names = set(train["filename"])
    val_names = set(val["filename"])
    test_names = set(test["filename"])

    assert len(train) == 2944
    assert len(val) == 736
    assert len(test) == 3669

    assert len(train_names) == len(train)
    assert len(val_names) == len(val)
    assert len(test_names) == len(test)

    assert not train_names.intersection(val_names)

    assert not train_names.intersection(test_names)

    assert not val_names.intersection(test_names)

    assert len(
        train_names | val_names | test_names
    ) == 7349

    print("\nDataset split verification: PASS")
    print("TRAIN:", len(train))
    print("VAL:", len(val))
    print("TEST:", len(test))
    print("Data leakage: NONE between split filenames")


# ============================================================
# 3. Verify all images and masks in one split
# ============================================================

def verify_dataset(split):

    dataset = SemanticSegmentationDataset(
        split=split,
        augment=False
    )

    pixel_counts = torch.zeros(
        3,
        dtype=torch.int64
    )

    class_presence = torch.zeros(
        3,
        dtype=torch.int64
    )

    empty_pet_masks = []

    print(f"\nVerifying {split.upper()} dataset...")

    for index in range(len(dataset)):

        image, mask = dataset[index]

        filename = (
            dataset.samples.iloc[index]["filename"]
        )

        # ----------------------------------------------------
        # Verify image and mask dimensions
        # ----------------------------------------------------

        assert image.shape == (3, 256, 256), filename

        assert mask.shape == (256, 256), filename

        # ----------------------------------------------------
        # Verify data types
        # ----------------------------------------------------

        assert image.dtype == torch.float32, filename

        assert mask.dtype == torch.int64, filename

        # ----------------------------------------------------
        # Verify image values and mask labels
        # ----------------------------------------------------

        assert torch.isfinite(image).all(), filename

        assert mask.min().item() >= 0, filename

        assert mask.max().item() < 3, filename

        # ----------------------------------------------------
        # Count pixels belonging to each class
        # ----------------------------------------------------

        counts = torch.bincount(
            mask.flatten(),
            minlength=3
        )

        pixel_counts += counts

        class_presence += (
            counts > 0
        ).long()

        # ----------------------------------------------------
        # Record empty pet masks without stopping verification
        # ----------------------------------------------------

        if counts[0].item() == 0:

            print(
                f"WARNING: No pet pixels: {filename}"
            )

            empty_pet_masks.append({

                "split": split.upper(),

                "filename": filename,

                "pet_pixels": counts[0].item(),

                "background_pixels": counts[1].item(),

                "border_pixels": counts[2].item(),

                "all_background": bool(
                    counts[1].item() == 256 * 256
                )
            })

        # ----------------------------------------------------
        # Display verification progress
        # ----------------------------------------------------

        if (
            (index + 1) % 250 == 0
            or index + 1 == len(dataset)
        ):

            print(
                f"Verified {index + 1}/{len(dataset)}"
            )

    # --------------------------------------------------------
    # Verify total pixel count
    # --------------------------------------------------------

    expected_pixels = (
        len(dataset) * 256 * 256
    )

    assert pixel_counts.sum().item() == expected_pixels

    # Verify that all three classes exist across the split.

    assert (pixel_counts > 0).all()

    percentages = (
        100 * pixel_counts.double()
        / expected_pixels
    )

    # --------------------------------------------------------
    # Create class distribution table
    # --------------------------------------------------------

    statistics = pd.DataFrame({

        "split": split.upper(),

        "class_id": [0, 1, 2],

        "class_name": CLASS_NAMES,

        "pixel_count": pixel_counts.tolist(),

        "pixel_percentage": percentages.tolist(),

        "images_containing_class":
            class_presence.tolist(),

        "total_images": len(dataset)
    })

    print("\nClass distribution:")

    print(
        statistics.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print(
        f"\n{split.upper()} full verification: PASS"
    )

    print(
        f"{split.upper()} masks without pet pixels: "
        f"{len(empty_pet_masks)}"
    )

    return statistics, empty_pet_masks


# ============================================================
# 4. Verify paired horizontal flip
# ============================================================

def verify_augmentation():

    original = SemanticSegmentationDataset(
        split="train",
        augment=False
    )

    augmented = SemanticSegmentationDataset(
        split="train",
        augment=True
    )

    assert augmented.augment is True

    val = SemanticSegmentationDataset("val")

    assert val.augment is False

    indices = [0, 100, 500, 1000, 2000]

    for index in indices:

        original_image, original_mask = original[index]

        # ----------------------------------------------------
        # Force horizontal flip
        # ----------------------------------------------------

        with patch(
            "src.milestone2.semantic_dataset.torch.rand",
            return_value=torch.tensor([0.0])
        ):

            flipped_image, flipped_mask = augmented[index]

        assert torch.equal(
            flipped_image,
            original_image.flip(-1)
        )

        assert torch.equal(
            flipped_mask,
            original_mask.flip(-1)
        )

        # ----------------------------------------------------
        # Force no horizontal flip
        # ----------------------------------------------------

        with patch(
            "src.milestone2.semantic_dataset.torch.rand",
            return_value=torch.tensor([0.9])
        ):

            unchanged_image, unchanged_mask = augmented[index]

        assert torch.equal(
            unchanged_image,
            original_image
        )

        assert torch.equal(
            unchanged_mask,
            original_mask
        )

    print("\nPaired augmentation verification: PASS")
    print("Image and mask flip together: PASS")
    print("VAL augmentation disabled: PASS")


# ============================================================
# 5. Undo ImageNet normalization
# ============================================================

def denormalize(image):

    mean = torch.tensor(
        IMAGENET_MEAN
    ).view(3, 1, 1)

    std = torch.tensor(
        IMAGENET_STD
    ).view(3, 1, 1)

    image = image * std + mean

    return (
        image
        .clamp(0, 1)
        .permute(1, 2, 0)
        .numpy()
    )


# ============================================================
# 6. Visualize image, mask and overlay
# ============================================================

def visualize_dataset(split):

    dataset = SemanticSegmentationDataset(
        split=split,
        augment=False
    )

    colors = np.array([

        [0.15, 0.75, 0.35],  # Pet

        [0.15, 0.35, 0.85],  # Background

        [1.00, 0.80, 0.10]   # Border

    ])

    cmap = ListedColormap(colors)

    rng = np.random.default_rng(42)

    indices = rng.choice(
        len(dataset),
        size=6,
        replace=False
    )

    fig, axes = plt.subplots(
        6, 3,
        figsize=(11, 18)
    )

    for row, index in enumerate(indices):

        image, mask = dataset[int(index)]

        rgb = denormalize(image)

        mask_array = mask.numpy()

        colored_mask = colors[mask_array]

        overlay = (
            0.65 * rgb
            + 0.35 * colored_mask
        )

        filename = (
            dataset.samples.iloc[int(index)]["filename"]
        )

        axes[row, 0].imshow(rgb)

        axes[row, 0].set_title(
            filename,
            fontsize=9
        )

        axes[row, 1].imshow(
            mask_array,
            cmap=cmap,
            vmin=0,
            vmax=2,
            interpolation="nearest"
        )

        axes[row, 1].set_title(
            "Ground Truth Mask"
        )

        axes[row, 2].imshow(
            np.clip(overlay, 0, 1)
        )

        axes[row, 2].set_title(
            "Mask Overlay"
        )

        for axis in axes[row]:

            axis.axis("off")

    fig.suptitle(
        f"{split.upper()} Semantic Segmentation Samples\n"
        "Green: Pet | Blue: Background | Yellow: Border",
        fontsize=15
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.96]
    )

    output_path = (
        OUTPUT_DIR
        / f"{split}_dataset_visualization.png"
    )

    fig.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(
        f"{split.upper()} visualization: SAVED"
    )


# ============================================================
# 7. Visualize masks without pet pixels
# ============================================================

def visualize_empty_pet_masks(warnings):

    if len(warnings) == 0:

        print(
            "No empty pet masks to visualize."
        )

        return

    colors = np.array([

        [0.15, 0.75, 0.35],

        [0.15, 0.35, 0.85],

        [1.00, 0.80, 0.10]

    ])

    cmap = ListedColormap(colors)

    datasets = {

        "TRAIN": SemanticSegmentationDataset(
            split="train",
            augment=False
        ),

        "VAL": SemanticSegmentationDataset(
            split="val",
            augment=False
        )
    }

    # Generate a separate figure for each problematic mask.

    output_folder = (
        OUTPUT_DIR / "empty_pet_mask_examples"
    )

    output_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    for warning in warnings:

        split = warning["split"]

        filename = warning["filename"]

        dataset = datasets[split]

        matches = np.flatnonzero(
            dataset.samples["filename"].to_numpy()
            == filename
        )

        assert len(matches) == 1

        image, mask = dataset[int(matches[0])]

        rgb = denormalize(image)

        mask_array = mask.numpy()

        colored_mask = colors[mask_array]

        overlay = (
            0.65 * rgb
            + 0.35 * colored_mask
        )

        fig, axes = plt.subplots(
            1, 3,
            figsize=(12, 4)
        )

        axes[0].imshow(rgb)

        axes[0].set_title("Original Image")

        axes[1].imshow(
            mask_array,
            cmap=cmap,
            vmin=0,
            vmax=2,
            interpolation="nearest"
        )

        axes[1].set_title("Ground Truth Mask")

        axes[2].imshow(
            np.clip(overlay, 0, 1)
        )

        axes[2].set_title("Mask Overlay")

        for ax in axes:

            ax.axis("off")

        fig.suptitle(
            f"{split}: {filename}\n"
            "Warning: Ground truth contains no pet pixels"
        )

        fig.tight_layout()

        output_path = (
            output_folder
            / f"{split.lower()}_{filename}.png"
        )

        fig.savefig(
            output_path,
            dpi=180,
            bbox_inches="tight"
        )

        plt.close(fig)

    print(
        "Empty pet mask visualizations: SAVED"
    )


# ============================================================
# 8. Plot class distribution
# ============================================================

def plot_class_distribution(statistics):

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    positions = np.arange(3)

    width = 0.35

    train = statistics.loc[
        statistics["split"] == "TRAIN"
    ]

    val = statistics.loc[
        statistics["split"] == "VAL"
    ]

    ax.bar(
        positions - width / 2,
        train["pixel_percentage"],
        width,
        label="TRAIN"
    )

    ax.bar(
        positions + width / 2,
        val["pixel_percentage"],
        width,
        label="VAL"
    )

    ax.set_xticks(positions)

    ax.set_xticklabels(CLASS_NAMES)

    ax.set_ylabel("Pixel percentage (%)")

    ax.set_title(
        "Semantic Segmentation Class Distribution"
    )

    for container in ax.containers:

        ax.bar_label(
            container,
            fmt="%.2f%%",
            fontsize=9
        )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.25
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "class_distribution.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Class distribution figure: SAVED")


# ============================================================
# 9. Save annotation warnings
# ============================================================

def save_annotation_warnings(warnings):

    columns = [

        "split",

        "filename",

        "pet_pixels",

        "background_pixels",

        "border_pixels",

        "all_background"
    ]

    dataframe = pd.DataFrame(
        warnings,
        columns=columns
    )

    dataframe.to_csv(
        WARNING_PATH,
        index=False
    )

    print("\n========================================")
    print("ANNOTATION WARNINGS")
    print("========================================")

    if len(dataframe) == 0:

        print(
            "No masks without pet pixels found."
        )

    else:

        print(
            dataframe.to_string(index=False)
        )

    print(
        "\nTotal masks without pet pixels:",
        len(dataframe)
    )

    print(
        "Warning file saved to:",
        WARNING_PATH
    )

    return dataframe


# ============================================================
# 10. Main
# ============================================================

def main():

    torch.set_num_threads(4)

    print("\n========================================")
    print("FULL SEMANTIC DATASET VERIFICATION")
    print("========================================")

    # --------------------------------------------------------
    # Verify original dataset splits
    # --------------------------------------------------------

    verify_splits()

    # --------------------------------------------------------
    # Verify all TRAIN and VAL images and masks
    # --------------------------------------------------------

    train_stats, train_warnings = verify_dataset(
        "train"
    )

    val_stats, val_warnings = verify_dataset(
        "val"
    )

    # --------------------------------------------------------
    # Save combined class distribution
    # --------------------------------------------------------

    statistics = pd.concat(
        [train_stats, val_stats],
        ignore_index=True
    )

    statistics.to_csv(
        OUTPUT_DIR / "class_distribution.csv",
        index=False
    )

    # --------------------------------------------------------
    # Save annotation warnings
    # --------------------------------------------------------

    all_warnings = (
        train_warnings + val_warnings
    )

    warning_table = save_annotation_warnings(
        all_warnings
    )

    # --------------------------------------------------------
    # Verify paired augmentation
    # --------------------------------------------------------

    verify_augmentation()

    # --------------------------------------------------------
    # Generate visualizations
    # --------------------------------------------------------

    visualize_dataset("train")

    visualize_dataset("val")

    visualize_empty_pet_masks(
        all_warnings
    )

    plot_class_distribution(statistics)

    # --------------------------------------------------------
    # Final verification summary
    # --------------------------------------------------------

    print("\n========================================")
    print("FINAL DATASET VERIFICATION SUMMARY")
    print("========================================")

    print("Verified TRAIN images: 2944")

    print("Verified VAL images: 736")

    print("Total verified images and masks: 3680")

    print(
        "TRAIN masks without pet pixels:",
        len(train_warnings)
    )

    print(
        "VAL masks without pet pixels:",
        len(val_warnings)
    )

    print(
        "Total masks without pet pixels:",
        len(warning_table)
    )

    print("Removed images: 0")

    print("Modified ground truth masks: 0")

    print("Original dataset splits preserved: YES")

    print("TEST images and masks not evaluated")

    print("\nOutput directory:")

    print(OUTPUT_DIR)

    print("\n========================================")

    print("ALL SEMANTIC DATASET TESTS PASSED")

    if len(warning_table) > 0:

        print(
            "Annotation warnings detected - review required."
        )

    print("========================================")


if __name__ == "__main__":

    main()
