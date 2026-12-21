
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from PIL import Image

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from src.milestone2.datasets import (
    PROJECT_ROOT,
    IMAGES_DIR,
    MASKS_DIR
)

from src.milestone2.instance_dataset import (
    InstanceSegmentationDataset,
    get_instance_dataloader,
    build_instance_target
)

from src.milestone2.semantic_dataset import (
    SemanticSegmentationDataset
)


OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "milestone2"
    / "instance_segmentation"
    / "original_resolution_verification"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

EXPECTED_SIZES = {
    "train": 2944,
    "val": 736
}

COMPARISON_SIZE = 256


# ============================================================
# 1. Convert target into one binary mask
# ============================================================

def get_binary_mask(image, target):

    height, width = image.shape[-2:]

    if len(target["labels"]) == 0:

        return torch.zeros(
            (height, width),
            dtype=torch.uint8
        )

    assert len(target["labels"]) == 1

    return target["masks"][0]


# ============================================================
# 2. Verify bounding boxes and target structure
# ============================================================

def verify_target(image, target):

    height, width = image.shape[-2:]

    objects = len(target["labels"])

    assert objects in [0, 1]

    assert image.shape == (3, height, width)

    assert image.dtype == torch.float32

    assert torch.isfinite(image).all()

    assert image.min().item() >= 0

    assert image.max().item() <= 1

    assert target["boxes"].shape == (objects, 4)

    assert target["masks"].shape == (
        objects, height, width
    )

    assert target["area"].shape == (objects,)

    assert target["iscrowd"].shape == (objects,)

    assert target["boxes"].dtype == torch.float32

    assert target["labels"].dtype == torch.int64

    assert target["masks"].dtype == torch.uint8

    assert target["area"].dtype == torch.float32

    assert target["iscrowd"].dtype == torch.int64

    assert target["image_id"].numel() == 1

    if objects == 0:

        return 0, 0.0

    assert target["labels"].tolist() == [1]

    assert target["iscrowd"].tolist() == [0]

    mask = target["masks"][0]

    assert ((mask == 0) | (mask == 1)).all()

    ys, xs = torch.where(mask == 1)

    assert len(xs) > 0

    expected_box = torch.tensor(

        [
            xs.min().item(),
            ys.min().item(),
            xs.max().item() + 1,
            ys.max().item() + 1
        ],

        dtype=torch.float32
    )

    assert torch.equal(
        target["boxes"][0],
        expected_box
    )

    xmin, ymin, xmax, ymax = (
        target["boxes"][0].tolist()
    )

    assert 0 <= xmin < xmax <= width

    assert 0 <= ymin < ymax <= height

    mask_area = int(mask.sum().item())

    box_area = (
        (xmax - xmin) * (ymax - ymin)
    )

    assert target["area"].item() == mask_area

    assert box_area >= mask_area

    return mask_area, box_area


# ============================================================
# 3. Synthetic target tests
# ============================================================

def verify_synthetic_targets():

    # Non-square image with a rectangular object.

    mask = np.zeros(
        (180, 320),
        dtype=np.uint8
    )

    mask[20:100, 50:150] = 1

    target = build_instance_target(
        mask,
        image_id=0
    )

    assert target["masks"].shape == (
        1, 180, 320
    )

    assert torch.equal(

        target["boxes"],

        torch.tensor([
            [50., 20., 150., 100.]
        ])
    )

    assert target["area"].item() == 8000

    # Empty non-square image.

    empty = build_instance_target(

        np.zeros(
            (180, 320),
            dtype=np.uint8
        ),

        image_id=1
    )

    assert empty["boxes"].shape == (0, 4)

    assert empty["masks"].shape == (
        0, 180, 320
    )

    # Single pixel at image boundary.

    mask = np.zeros(
        (180, 320),
        dtype=np.uint8
    )

    mask[-1, -1] = 1

    target = build_instance_target(
        mask,
        image_id=2
    )

    assert torch.equal(

        target["boxes"],

        torch.tensor([
            [319., 179., 320., 180.]
        ])
    )

    print("Variable-size synthetic targets: PASS")


# ============================================================
# 4. Full split verification
# ============================================================

def verify_split(split):

    dataset = InstanceSegmentationDataset(

        split=split,

        augment=False,

        image_size=None
    )

    semantic = SemanticSegmentationDataset(

        split=split,

        augment=False
    )

    assert len(dataset) == EXPECTED_SIZES[split]

    assert len(dataset) == len(semantic)

    assert (

        dataset.samples["filename"].tolist()

        == semantic.samples["filename"].tolist()
    )

    assert dataset.samples["filename"].is_unique

    records = []

    print(f"\nVerifying {split.upper()}...")

    for index in range(len(dataset)):

        image, target = dataset[index]

        filename = (
            dataset.samples.iloc[index]["filename"]
        )

        height, width = image.shape[-2:]

        # Check that the image retains its original dimensions.

        with Image.open(
            IMAGES_DIR / filename
        ) as original:

            assert original.size == (
                width, height
            ), filename

        mask_path = (

            MASKS_DIR
            / f"{Path(filename).stem}.png"
        )

        with Image.open(mask_path) as source:

            original_trimap = np.array(source)

        mask_area, box_area = verify_target(
            image,
            target
        )

        binary_mask = get_binary_mask(
            image,
            target
        )

        # Verify exact match with original trimap.

        expected_pet = torch.from_numpy(

            (original_trimap == 1).astype(np.uint8)
        )

        assert torch.equal(
            binary_mask,
            expected_pet
        ), filename

        # Verify agreement with semantic mask at 256 x 256.

        resized_pet = Image.fromarray(

            binary_mask.numpy()

        ).resize(

            (
                COMPARISON_SIZE,
                COMPARISON_SIZE
            ),

            resample=Image.Resampling.NEAREST
        )

        resized_pet = torch.from_numpy(
            np.array(resized_pet)
        )

        _, semantic_mask = semantic[index]

        semantic_pet = (
            semantic_mask == 0
        ).to(torch.uint8)

        assert torch.equal(

            resized_pet,

            semantic_pet

        ), f"Semantic mismatch: {filename}"

        assert target["image_id"].item() == index

        original_objects = len(
            target["labels"]
        )

        resized_objects = int(
            resized_pet.any().item()
        )

        records.append({

            "split": split.upper(),

            "filename": filename,

            "image_id": index,

            "height": height,

            "width": width,

            "aspect_ratio": width / height,

            "number_of_objects": original_objects,

            "mask_area_pixels": mask_area,

            "box_area_pixels": box_area,

            "original_empty_mask":
                original_objects == 0,

            "empty_mask_at_256":
                resized_objects == 0,

            "object_lost_after_resize":
                original_objects == 1
                and resized_objects == 0,

            "semantic_mask_match": True
        })

        if original_objects == 0:

            print(
                f"WARNING: Original empty target: {filename}"
            )

        if (
            (index + 1) % 250 == 0
            or index + 1 == len(dataset)
        ):

            print(
                f"Verified {index + 1}/{len(dataset)}"
            )

    dataframe = pd.DataFrame(records)

    print(f"\n{split.upper()} verification: PASS")

    print("Images:", len(dataframe))

    print(

        "Original empty masks:",

        dataframe["original_empty_mask"].sum()
    )

    print(

        "Empty masks at 256:",

        dataframe["empty_mask_at_256"].sum()
    )

    print(

        "Objects lost during resizing:",

        dataframe["object_lost_after_resize"].sum()
    )

    print(

        "Exact semantic mask matches:",

        dataframe["semantic_mask_match"].sum()
    )

    return dataframe


# ============================================================
# 5. Verify horizontal flip with variable image widths
# ============================================================

def verify_augmentation():

    original = InstanceSegmentationDataset(

        "train",

        augment=False
    )

    augmented = InstanceSegmentationDataset(

        "train",

        augment=True
    )

    indices = [0, 100, 500, 1000, 2000]

    empty_indices = np.flatnonzero(

        original.samples["filename"].to_numpy()

        == "saint_bernard_108.jpg"
    )

    assert len(empty_indices) == 1

    indices.append(int(empty_indices[0]))

    for index in indices:

        image, target = original[index]

        width = image.shape[-1]

        with patch(

            "src.milestone2.instance_dataset.torch.rand",

            return_value=torch.tensor([0.0])
        ):

            flipped_image, flipped_target = (
                augmented[index]
            )

        assert torch.equal(

            flipped_image,

            image.flip(-1)
        )

        assert torch.equal(

            flipped_target["masks"],

            target["masks"].flip(-1)
        )

        assert torch.equal(

            flipped_target["labels"],

            target["labels"]
        )

        assert torch.equal(

            flipped_target["area"],

            target["area"]
        )

        if len(target["labels"]) == 1:

            xmin, ymin, xmax, ymax = (
                target["boxes"][0].tolist()
            )

            expected_box = torch.tensor(

                [[
                    width - xmax,
                    ymin,
                    width - xmin,
                    ymax
                ]],

                dtype=torch.float32
            )

            assert torch.equal(

                flipped_target["boxes"],

                expected_box
            )

        else:

            assert flipped_target["boxes"].shape == (
                0, 4
            )

        # Verify no-flip branch.

        with patch(

            "src.milestone2.instance_dataset.torch.rand",

            return_value=torch.tensor([0.9])
        ):

            unchanged_image, unchanged_target = (
                augmented[index]
            )

        assert torch.equal(
            unchanged_image,
            image
        )

        for key in target:

            assert torch.equal(
                unchanged_target[key],
                target[key]
            )

    assert not InstanceSegmentationDataset(
        "val"
    ).augment

    print("\nVariable-resolution augmentation: PASS")

    print("Bounding box transformation: PASS")

    print("Empty target augmentation: PASS")


# ============================================================
# 6. Verify variable-resolution DataLoader
# ============================================================

def verify_dataloader():

    loader = get_instance_dataloader(

        split="train",

        batch_size=4,

        num_workers=0,

        seed=42
    )

    images, targets = next(iter(loader))

    assert isinstance(images, list)

    assert isinstance(targets, list)

    assert len(images) == len(targets) == 4

    for image, target in zip(images, targets):

        verify_target(
            image,
            target
        )

    print("\nVariable-resolution DataLoader: PASS")

    for i, image in enumerate(images):

        print(
            f"Image {i + 1}: {tuple(image.shape)}"
        )


# ============================================================
# 7. Visualize original-resolution targets
# ============================================================

def visualize_targets(split):

    dataset = InstanceSegmentationDataset(

        split=split,

        augment=False
    )

    rng = np.random.default_rng(42)

    indices = rng.choice(

        len(dataset),

        size=6,

        replace=False
    )

    fig, axes = plt.subplots(

        6, 3,

        figsize=(13, 18)
    )

    for row, index in enumerate(indices):

        image, target = dataset[int(index)]

        rgb = image.permute(
            1, 2, 0
        ).numpy()

        mask = get_binary_mask(
            image,
            target
        ).numpy()

        height, width = mask.shape

        overlay = rgb.copy()

        pet = mask == 1

        overlay[pet] = (

            0.6 * rgb[pet]

            + 0.4 * np.array([0., 1., 0.])
        )

        filename = dataset.samples.iloc[
            int(index)
        ]["filename"]

        axes[row, 0].imshow(rgb)

        axes[row, 0].set_title(

            f"{filename}\n{width} x {height}",

            fontsize=9
        )

        axes[row, 1].imshow(

            mask,

            cmap="gray",

            vmin=0,

            vmax=1
        )

        axes[row, 1].set_title("Original Pet Mask")

        axes[row, 2].imshow(
            np.clip(overlay, 0, 1)
        )

        if len(target["labels"]) == 1:

            xmin, ymin, xmax, ymax = (
                target["boxes"][0].tolist()
            )

            rectangle = Rectangle(

                (xmin - 0.5, ymin - 0.5),

                xmax - xmin,

                ymax - ymin,

                linewidth=2,

                edgecolor="red",

                facecolor="none"
            )

            axes[row, 2].add_patch(rectangle)

        axes[row, 2].set_title("Mask + Bounding Box")

        for ax in axes[row]:

            ax.axis("off")

    fig.suptitle(

        f"{split.upper()} Original Resolution Targets",

        fontsize=15
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.96]
    )

    fig.savefig(

        OUTPUT_DIR
        / f"{split}_original_targets.png",

        dpi=180,

        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"{split.upper()} visualization: SAVED")


# ============================================================
# 8. Plot original image dimensions
# ============================================================

def plot_image_dimensions(records):

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5)
    )

    for split in ["TRAIN", "VAL"]:

        data = records.loc[
            records["split"] == split
        ]

        axes[0].scatter(

            data["width"],

            data["height"],

            s=8,

            alpha=0.3,

            label=split
        )

        axes[1].hist(

            data["aspect_ratio"],

            bins=30,

            alpha=0.5,

            density=True,

            label=split
        )

    axes[0].set_xlabel("Original Width")

    axes[0].set_ylabel("Original Height")

    axes[0].set_title("Image Dimensions")

    axes[1].set_xlabel("Width / Height")

    axes[1].set_ylabel("Density")

    axes[1].set_title("Aspect Ratio Distribution")

    for ax in axes:

        ax.legend()

        ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(

        OUTPUT_DIR / "original_image_dimensions.png",

        dpi=200
    )

    plt.close(fig)

    print("Original image dimensions figure: SAVED")


# ============================================================
# 9. Main verification
# ============================================================

def main():

    torch.set_num_threads(4)

    print("\n========================================")

    print("ORIGINAL RESOLUTION DATASET VERIFICATION")

    print("========================================")

    verify_synthetic_targets()

    train = verify_split("train")

    val = verify_split("val")

    records = pd.concat(

        [train, val],

        ignore_index=True
    )

    assert len(records) == 3680

    assert records["filename"].is_unique

    assert records["semantic_mask_match"].all()

    records.to_csv(

        OUTPUT_DIR
        / "original_resolution_statistics.csv",

        index=False
    )

    summary = records.groupby("split").agg(

        total_images=("filename", "count"),

        min_width=("width", "min"),

        max_width=("width", "max"),

        mean_width=("width", "mean"),

        min_height=("height", "min"),

        max_height=("height", "max"),

        mean_height=("height", "mean"),

        original_empty_masks=(
            "original_empty_mask", "sum"
        ),

        empty_masks_at_256=(
            "empty_mask_at_256", "sum"
        ),

        objects_lost_after_resize=(
            "object_lost_after_resize", "sum"
        ),

        semantic_mask_matches=(
            "semantic_mask_match", "sum"
        )

    ).reset_index()

    summary.to_csv(

        OUTPUT_DIR
        / "original_resolution_summary.csv",

        index=False
    )

    records.loc[

        records["original_empty_mask"]

        | records["empty_mask_at_256"]

    ].to_csv(

        OUTPUT_DIR
        / "annotation_warnings.csv",

        index=False
    )

    verify_augmentation()

    verify_dataloader()

    visualize_targets("train")

    visualize_targets("val")

    plot_image_dimensions(records)

    print("\n========================================")

    print("FINAL ORIGINAL RESOLUTION SUMMARY")

    print("========================================")

    print(summary.to_string(index=False))

    print("\nVerified images:", len(records))

    print("Original dimensions preserved: YES")

    print("Semantic mask agreement: 100%")

    print("Removed images: 0")

    print("Modified ground truth masks: 0")

    print("TEST images not processed")

    print("\nOutput directory:", OUTPUT_DIR)

    print("\nALL ORIGINAL RESOLUTION TESTS PASSED")


if __name__ == "__main__":

    main()
