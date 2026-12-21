
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from src.milestone2.datasets import PROJECT_ROOT

from src.milestone2.instance_dataset import (
    InstanceSegmentationDataset,
    build_instance_target,
    get_instance_dataloader
)

from src.milestone2.semantic_dataset import (
    SemanticSegmentationDataset
)


# ============================================================
# 1. Settings
# ============================================================

IMAGE_SIZE = 256

SEED = 42

EXPECTED_IMAGES = {
    "train": 2944,
    "val": 736
}

EXPECTED_EMPTY_MASKS = {
    "train": 7,
    "val": 0
}

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "milestone2"
    / "instance_segmentation"
    / "dataset_verification"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. Verify target generation using synthetic masks
# ============================================================

def verify_synthetic_targets():

    # Test 1: Normal rectangular object

    mask = np.zeros(
        (256, 256),
        dtype=np.uint8
    )

    mask[30:80, 20:60] = 1

    target = build_instance_target(
        mask,
        image_id=0
    )

    expected_box = torch.tensor(
        [[20., 30., 60., 80.]]
    )

    assert torch.equal(
        target["boxes"],
        expected_box
    )

    assert target["area"].item() == 2000

    assert target["labels"].tolist() == [1]

    print("Synthetic rectangular object: PASS")

    # Test 2: Single-pixel object

    mask = np.zeros(
        (256, 256),
        dtype=np.uint8
    )

    mask[255, 255] = 1

    target = build_instance_target(
        mask,
        image_id=1
    )

    expected_box = torch.tensor(
        [[255., 255., 256., 256.]]
    )

    assert torch.equal(
        target["boxes"],
        expected_box
    )

    assert target["area"].item() == 1

    print("Single-pixel object and boundary handling: PASS")

    # Test 3: Empty mask

    mask = np.zeros(
        (256, 256),
        dtype=np.uint8
    )

    target = build_instance_target(
        mask,
        image_id=2
    )

    assert target["boxes"].shape == (0, 4)

    assert target["labels"].shape == (0,)

    assert target["masks"].shape == (0, 256, 256)

    assert target["area"].shape == (0,)

    print("Synthetic empty target: PASS")

    # Test 4: Full image mask

    mask = np.ones(
        (256, 256),
        dtype=np.uint8
    )

    target = build_instance_target(
        mask,
        image_id=3
    )

    assert torch.equal(

        target["boxes"],

        torch.tensor(
            [[0., 0., 256., 256.]]
        )
    )

    assert target["area"].item() == 65536

    print("Full image bounding box: PASS")


# ============================================================
# 3. Verify one instance target
# ============================================================

def verify_target(image, target, filename):

    assert image.shape == (
        3, IMAGE_SIZE, IMAGE_SIZE
    ), filename

    assert image.dtype == torch.float32

    assert torch.isfinite(image).all()

    assert image.min().item() >= 0

    assert image.max().item() <= 1

    boxes = target["boxes"]

    labels = target["labels"]

    masks = target["masks"]

    areas = target["area"]

    iscrowd = target["iscrowd"]

    number_of_objects = len(labels)

    assert number_of_objects in [0, 1]

    assert boxes.shape == (
        number_of_objects, 4
    )

    assert masks.shape == (
        number_of_objects,
        IMAGE_SIZE,
        IMAGE_SIZE
    )

    assert areas.shape == (
        number_of_objects,
    )

    assert iscrowd.shape == (
        number_of_objects,
    )

    assert boxes.dtype == torch.float32

    assert labels.dtype == torch.int64

    assert masks.dtype == torch.uint8

    assert areas.dtype == torch.float32

    assert iscrowd.dtype == torch.int64

    assert target["image_id"].numel() == 1

    # --------------------------------------------------------
    # Empty target
    # --------------------------------------------------------

    if number_of_objects == 0:

        return 0, 0, 0

    # --------------------------------------------------------
    # Non-empty target
    # --------------------------------------------------------

    assert labels.tolist() == [1]

    assert iscrowd.tolist() == [0]

    mask = masks[0]

    assert ((mask == 0) | (mask == 1)).all()

    mask_area = int(mask.sum().item())

    assert mask_area > 0

    assert areas[0].item() == mask_area

    xmin, ymin, xmax, ymax = (
        boxes[0].tolist()
    )

    assert 0 <= xmin < xmax <= IMAGE_SIZE

    assert 0 <= ymin < ymax <= IMAGE_SIZE

    ys, xs = torch.where(mask == 1)

    expected_box = torch.tensor([

        xs.min().item(),

        ys.min().item(),

        xs.max().item() + 1,

        ys.max().item() + 1

    ], dtype=torch.float32)

    assert torch.equal(
        boxes[0],
        expected_box
    ), f"Incorrect bounding box: {filename}"

    box_area = (
        (xmax - xmin)
        * (ymax - ymin)
    )

    assert box_area >= mask_area

    return number_of_objects, mask_area, box_area


# ============================================================
# 4. Verify entire TRAIN or VAL split
# ============================================================

def verify_dataset(split):

    instance_dataset = InstanceSegmentationDataset(
        split=split,
        augment=False
    )

    semantic_dataset = SemanticSegmentationDataset(
        split=split,
        augment=False
    )

    assert len(instance_dataset) == (
        EXPECTED_IMAGES[split]
    )

    assert len(instance_dataset) == len(
        semantic_dataset
    )

    instance_names = (
        instance_dataset.samples["filename"].tolist()
    )

    semantic_names = (
        semantic_dataset.samples["filename"].tolist()
    )

    assert instance_names == semantic_names

    assert len(set(instance_names)) == len(
        instance_names
    )

    records = []

    empty_masks = []

    image_ids = set()

    print(f"\nVerifying {split.upper()}...")

    for index in range(len(instance_dataset)):

        image, target = instance_dataset[index]

        _, semantic_mask = semantic_dataset[index]

        filename = instance_names[index]

        # Validate image and target.

        objects, mask_area, box_area = verify_target(

            image,

            target,

            filename
        )

        image_id = int(
            target["image_id"].item()
        )

        assert image_id not in image_ids

        image_ids.add(image_id)

        # ----------------------------------------------------
        # Verify exact agreement with semantic pet mask.
        #
        # Semantic Pet = 0
        # Instance Pet = 1
        # ----------------------------------------------------

        semantic_pet = (
            semantic_mask == 0
        ).to(torch.uint8)

        if objects == 0:

            instance_pet = torch.zeros_like(
                semantic_pet
            )

            empty_masks.append({

                "split": split.upper(),

                "filename": filename,

                "image_id": image_id
            })

            print(
                f"WARNING: Empty target: {filename}"
            )

        else:

            instance_pet = target["masks"][0]

        assert torch.equal(

            semantic_pet,

            instance_pet

        ), f"Semantic/instance mask mismatch: {filename}"

        # ----------------------------------------------------
        # Store statistics
        # ----------------------------------------------------

        if objects == 1:

            xmin, ymin, xmax, ymax = (
                target["boxes"][0].tolist()
            )

        else:

            xmin = ymin = xmax = ymax = np.nan

        records.append({

            "split": split.upper(),

            "filename": filename,

            "image_id": image_id,

            "number_of_objects": objects,

            "mask_area_pixels": mask_area,

            "box_area_pixels": box_area,

            "xmin": xmin,

            "ymin": ymin,

            "xmax": xmax,

            "ymax": ymax,

            "mask_to_box_ratio": (
                mask_area / box_area
                if box_area > 0
                else np.nan
            )
        })

        if (

            (index + 1) % 250 == 0

            or index + 1 == len(instance_dataset)

        ):

            print(
                f"Verified {index + 1}/{len(instance_dataset)}"
            )

    assert len(empty_masks) == (
        EXPECTED_EMPTY_MASKS[split]
    )

    dataframe = pd.DataFrame(records)

    summary = {

        "split": split.upper(),

        "total_images": len(instance_dataset),

        "images_with_objects": int(

            dataframe["number_of_objects"].sum()
        ),

        "empty_targets": len(empty_masks),

        "semantic_mask_matches": len(instance_dataset),

        "mean_pet_mask_area": float(

            dataframe.loc[

                dataframe["number_of_objects"] == 1,

                "mask_area_pixels"

            ].mean()
        ),

        "mean_bounding_box_area": float(

            dataframe.loc[

                dataframe["number_of_objects"] == 1,

                "box_area_pixels"

            ].mean()
        )
    }

    print(f"\n{split.upper()} verification: PASS")

    print("Images:", len(instance_dataset))

    print(
        "Images with objects:",
        summary["images_with_objects"]
    )

    print("Empty targets:", len(empty_masks))

    print(
        "Exact semantic mask matches:",
        summary["semantic_mask_matches"]
    )

    return dataframe, empty_masks, summary


# ============================================================
# 5. Verify horizontal flip of image, mask and bounding box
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

    # Also test a known empty target.

    empty_index = np.flatnonzero(

        original.samples["filename"].to_numpy()

        == "saint_bernard_108.jpg"
    )

    assert len(empty_index) == 1

    indices.append(int(empty_index[0]))

    for index in indices:

        image, target = original[index]

        # Force horizontal flip.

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

        # Verify transformed bounding box.

        if len(target["labels"]) == 1:

            xmin, ymin, xmax, ymax = (
                target["boxes"][0].tolist()
            )

            expected_box = torch.tensor([

                [

                    IMAGE_SIZE - xmax,

                    ymin,

                    IMAGE_SIZE - xmin,

                    ymax

                ]

            ], dtype=torch.float32)

            assert torch.equal(

                flipped_target["boxes"],

                expected_box
            )

        else:

            assert flipped_target["boxes"].shape == (
                0, 4
            )

        # Force no flip.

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

    val_dataset = InstanceSegmentationDataset(
        "val"
    )

    assert val_dataset.augment is False

    print("\nPaired augmentation verification: PASS")

    print("Image horizontal flip: PASS")

    print("Mask horizontal flip: PASS")

    print("Bounding box transformation: PASS")

    print("Empty target augmentation: PASS")

    print("VAL augmentation disabled: PASS")


# ============================================================
# 6. Verify custom DataLoader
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

    assert len(images) == 4

    assert len(targets) == 4

    for image, target in zip(images, targets):

        verify_target(

            image,

            target,

            "DataLoader sample"
        )

    print("\nCustom DataLoader verification: PASS")


# ============================================================
# 7. Visualization helper
# ============================================================

def visualize_samples(
    dataset,
    indices,
    title,
    filename
):

    fig, axes = plt.subplots(

        len(indices),

        3,

        figsize=(11, 3.5 * len(indices)),

        squeeze=False
    )

    for row, index in enumerate(indices):

        image, target = dataset[int(index)]

        rgb = image.permute(
            1, 2, 0
        ).numpy()

        image_name = (

            dataset.samples.iloc[int(index)]

            ["filename"]
        )

        has_object = len(
            target["labels"]
        ) > 0

        if has_object:

            mask = target["masks"][0].numpy()

        else:

            mask = np.zeros(
                (256, 256),
                dtype=np.uint8
            )

        overlay = rgb.copy()

        pet_pixels = mask == 1

        overlay[pet_pixels] = (

            0.60 * rgb[pet_pixels]

            + 0.40 * np.array([0., 1., 0.])
        )

        # Original image

        axes[row, 0].imshow(rgb)

        axes[row, 0].set_title(

            image_name,

            fontsize=9
        )

        # Binary ground truth

        axes[row, 1].imshow(

            mask,

            cmap="gray",

            vmin=0,

            vmax=1,

            interpolation="nearest"
        )

        axes[row, 1].set_title(

            "Pet Mask"

            if has_object

            else "Empty Ground Truth"
        )

        # Overlay and bounding box

        axes[row, 2].imshow(

            np.clip(overlay, 0, 1)
        )

        if has_object:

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

            axes[row, 2].add_patch(
                rectangle
            )

            axes[row, 2].set_title(
                "Pet Mask + Bounding Box"
            )

        else:

            axes[row, 2].set_title(
                "Zero-object target"
            )

        for ax in axes[row]:

            ax.axis("off")

    fig.suptitle(title, fontsize=14)

    fig.tight_layout(

        rect=[0, 0, 1, 0.96]
    )

    fig.savefig(

        OUTPUT_DIR / filename,

        dpi=180,

        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"{filename}: SAVED")


# ============================================================
# 8. Visualize normal and empty targets
# ============================================================

def generate_visualizations(records):

    rng = np.random.default_rng(SEED)

    for split in ["train", "val"]:

        dataset = InstanceSegmentationDataset(

            split,

            augment=False
        )

        split_records = records.loc[

            records["split"] == split.upper()
        ]

        valid_indices = split_records.loc[

            split_records["number_of_objects"] == 1,

            "image_id"

        ].to_numpy()

        indices = rng.choice(

            valid_indices,

            size=6,

            replace=False
        )

        visualize_samples(

            dataset,

            indices,

            title=f"{split.upper()} Instance Targets",

            filename=f"{split}_instance_targets.png"
        )

    # Visualize all seven empty TRAIN targets.

    train_dataset = InstanceSegmentationDataset(

        "train",

        augment=False
    )

    empty_indices = records.loc[

        (records["split"] == "TRAIN")

        & (records["number_of_objects"] == 0),

        "image_id"

    ].tolist()

    if empty_indices:

        visualize_samples(

            train_dataset,

            empty_indices,

            title="TRAIN Empty Instance Targets",

            filename="train_empty_targets.png"
        )


# ============================================================
# 9. Plot bounding box and mask areas
# ============================================================

def plot_area_distribution(records):

    valid = records.loc[

        records["number_of_objects"] == 1
    ]

    fig, axes = plt.subplots(

        1,

        2,

        figsize=(12, 5)
    )

    for split in ["TRAIN", "VAL"]:

        data = valid.loc[

            valid["split"] == split
        ]

        axes[0].hist(

            data["mask_area_pixels"]
            / (IMAGE_SIZE ** 2) * 100,

            bins=np.linspace(0, 100, 21),

            alpha=0.5,

            density=True,

            label=split
        )

        axes[1].hist(

            data["box_area_pixels"]
            / (IMAGE_SIZE ** 2) * 100,

            bins=np.linspace(0, 100, 21),

            alpha=0.5,

            density=True,

            label=split
        )

    axes[0].set_title("Pet Mask Area")

    axes[1].set_title("Bounding Box Area")

    for ax in axes:

        ax.set_xlabel("Percentage of Image Area")

        ax.set_ylabel("Density")

        ax.legend()

        ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(

        OUTPUT_DIR / "instance_area_distribution.png",

        dpi=200
    )

    plt.close(fig)

    print("Instance area distribution: SAVED")


# ============================================================
# 10. Main
# ============================================================

def main():

    torch.set_num_threads(4)

    print("\n========================================")

    print("FULL INSTANCE DATASET VERIFICATION")

    print("========================================")

    verify_synthetic_targets()

    train_records, train_empty, train_summary = (
        verify_dataset("train")
    )

    val_records, val_empty, val_summary = (
        verify_dataset("val")
    )

    records = pd.concat(

        [train_records, val_records],

        ignore_index=True
    )

    assert len(records) == 3680

    assert records["filename"].is_unique

    records.to_csv(

        OUTPUT_DIR / "instance_dataset_statistics.csv",

        index=False
    )

    pd.DataFrame([

        train_summary,

        val_summary

    ]).to_csv(

        OUTPUT_DIR / "instance_dataset_summary.csv",

        index=False
    )

    pd.DataFrame(

        train_empty + val_empty,

        columns=[

            "split",

            "filename",

            "image_id"
        ]

    ).to_csv(

        OUTPUT_DIR / "empty_instance_targets.csv",

        index=False
    )

    verify_augmentation()

    verify_dataloader()

    generate_visualizations(records)

    plot_area_distribution(records)

    print("\n========================================")

    print("FINAL INSTANCE DATASET SUMMARY")

    print("========================================")

    print("Verified TRAIN images: 2944")

    print("Verified VAL images: 736")

    print("Total verified images: 3680")

    print(

        "Total images with objects:",

        int(records["number_of_objects"].sum())
    )

    print("TRAIN empty targets:", len(train_empty))

    print("VAL empty targets:", len(val_empty))

    print("Semantic/instance mask agreement: 100%")

    print("Removed images: 0")

    print("Original splits preserved: YES")

    print("TEST images not processed")

    print("\nCSV tables:", len(list(

        OUTPUT_DIR.glob("*.csv")
    )))

    print("PNG figures:", len(list(

        OUTPUT_DIR.glob("*.png")
    )))

    print("\nOutput directory:", OUTPUT_DIR)

    print("\nALL INSTANCE DATASET TESTS PASSED")


if __name__ == "__main__":

    main()
