
from pathlib import Path

import numpy as np
import torch

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import functional as TF

from src.milestone2.datasets import (
    load_split,
    IMAGES_DIR,
    MASKS_DIR
)


# ============================================================
# 1. Instance segmentation settings
# ============================================================

COMPARISON_SIZE = 256

IMAGE_SIZE = COMPARISON_SIZE

NUM_INSTANCE_CLASSES = 2

PET_CLASS_ID = 1

PET_TRIMAP_VALUE = 1

CLASS_NAMES = [
    "Background",
    "Pet"
]


# ============================================================
# 2. Build Mask R-CNN target
# ============================================================

def build_instance_target(binary_mask, image_id):

    binary_mask = np.asarray(binary_mask)

    if binary_mask.ndim != 2:

        raise ValueError(
            "Binary mask must be two-dimensional."
        )

    # --------------------------------------------------------
    # Memory-efficient binary mask validation.
    # Avoid np.isin temporary integer arrays.
    # --------------------------------------------------------

    if not (
        (binary_mask == 0)
        | (binary_mask == 1)
    ).all():

        raise ValueError(
            "Binary mask must contain only 0 and 1."
        )

    binary_mask = binary_mask.astype(
        np.uint8,
        copy=False
    )

    height, width = binary_mask.shape

    # --------------------------------------------------------
    # Empty target handling
    # --------------------------------------------------------

    if not binary_mask.any():

        return {

            "boxes": torch.zeros(
                (0, 4),
                dtype=torch.float32
            ),

            "labels": torch.zeros(
                (0,),
                dtype=torch.int64
            ),

            "masks": torch.zeros(
                (0, height, width),
                dtype=torch.uint8
            ),

            "image_id": torch.tensor(
                [image_id],
                dtype=torch.int64
            ),

            "area": torch.zeros(
                (0,),
                dtype=torch.float32
            ),

            "iscrowd": torch.zeros(
                (0,),
                dtype=torch.int64
            )
        }

    # --------------------------------------------------------
    # Compute bounding box.
    #
    # Find occupied rows and columns instead of allocating
    # coordinate arrays for every foreground pixel.
    # --------------------------------------------------------

    occupied_rows = np.flatnonzero(
        binary_mask.any(axis=1)
    )

    occupied_columns = np.flatnonzero(
        binary_mask.any(axis=0)
    )

    xmin = int(occupied_columns[0])

    ymin = int(occupied_rows[0])

    xmax = int(occupied_columns[-1]) + 1

    ymax = int(occupied_rows[-1]) + 1

    if xmax <= xmin or ymax <= ymin:

        raise ValueError(
            "Invalid bounding box dimensions."
        )

    # --------------------------------------------------------
    # Build target tensors
    # --------------------------------------------------------

    boxes = torch.tensor(

        [
            [xmin, ymin, xmax, ymax]
        ],

        dtype=torch.float32
    )

    labels = torch.tensor(

        [PET_CLASS_ID],

        dtype=torch.int64
    )

    masks = torch.from_numpy(

        np.ascontiguousarray(
            binary_mask
        )

    ).unsqueeze(0)

    area = torch.tensor(

        [float(binary_mask.sum())],

        dtype=torch.float32
    )

    iscrowd = torch.zeros(

        (1,),

        dtype=torch.int64
    )

    return {

        "boxes": boxes,

        "labels": labels,

        "masks": masks,

        "image_id": torch.tensor(
            [image_id],
            dtype=torch.int64
        ),

        "area": area,

        "iscrowd": iscrowd
    }


# ============================================================
# 3. Instance segmentation dataset
# ============================================================

class InstanceSegmentationDataset(Dataset):

    def __init__(
        self,
        split="train",
        augment=None,
        image_size=None
    ):

        self.split = split.lower()

        if self.split not in [
            "train",
            "val",
            "test"
        ]:

            raise ValueError(
                f"Invalid split: {split}"
            )

        self.samples = load_split(
            self.split
        )

        if augment is None:

            augment = self.split == "train"

        self.augment = bool(augment)

        if self.split != "train" and self.augment:

            raise ValueError(
                "Augmentation is allowed only on TRAIN."
            )

        # ----------------------------------------------------
        # Default:
        # Keep the original image resolution.
        #
        # Optional:
        # Resize to a fixed square resolution for comparison
        # or compatibility with earlier verification tests.
        # ----------------------------------------------------

        if image_size is not None:

            if (
                not isinstance(image_size, int)
                or image_size <= 0
            ):

                raise ValueError(
                    "image_size must be a positive integer "
                    "or None."
                )

        self.image_size = image_size


    # ========================================================
    # 4. Dataset length
    # ========================================================

    def __len__(self):

        return len(self.samples)


    # ========================================================
    # 5. Load one image and its instance target
    # ========================================================

    def __getitem__(self, index):

        sample = self.samples.iloc[index]

        filename = str(
            sample["filename"]
        )

        image_path = IMAGES_DIR / filename

        mask_path = (

            MASKS_DIR

            / f"{Path(filename).stem}.png"
        )

        if not image_path.is_file():

            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        if not mask_path.is_file():

            raise FileNotFoundError(
                f"Mask not found: {mask_path}"
            )

        # ----------------------------------------------------
        # A. Load RGB image
        # ----------------------------------------------------

        with Image.open(image_path) as image_file:

            image = image_file.convert("RGB")

        # ----------------------------------------------------
        # B. Load original trimap
        # ----------------------------------------------------

        with Image.open(mask_path) as mask_file:

            original_mask = np.array(
                mask_file
            )

        if original_mask.ndim != 2:

            raise ValueError(
                f"Invalid trimap dimensions: {filename}"
            )

        original_height, original_width = (
            original_mask.shape
        )

        if image.size != (
            original_width,
            original_height
        ):

            raise ValueError(

                f"Image and mask dimensions do not match: "
                f"{filename}"
            )

        # ----------------------------------------------------
        # C. Memory-efficient trimap validation
        #
        # Oxford-IIIT Pet trimap:
        # 1 = Pet
        # 2 = Background
        # 3 = Border
        #
        # Avoid np.isin temporary integer arrays.
        # ----------------------------------------------------

        if not (

            (original_mask == 1)

            | (original_mask == 2)

            | (original_mask == 3)

        ).all():

            raise ValueError(

                f"Unexpected trimap labels: {filename}"
            )

        # ----------------------------------------------------
        # D. Optional fixed-resolution resizing
        #
        # Official training uses image_size=None.
        # Mask R-CNN performs internal resizing.
        # ----------------------------------------------------

        if self.image_size is not None:

            new_size = (

                self.image_size,

                self.image_size
            )

            image = image.resize(

                new_size,

                resample=Image.Resampling.BILINEAR
            )

            mask_image = Image.fromarray(

                original_mask.astype(
                    np.uint8,
                    copy=False
                )
            )

            mask_image = mask_image.resize(

                new_size,

                resample=Image.Resampling.NEAREST
            )

            original_mask = np.array(
                mask_image
            )

        # ----------------------------------------------------
        # E. Build binary pet mask
        #
        # Pet pixels = 1
        # Background and border pixels = 0
        # ----------------------------------------------------

        binary_mask = (

            original_mask == PET_TRIMAP_VALUE

        ).astype(np.uint8)

        # Original trimap is no longer needed.

        del original_mask

        # ----------------------------------------------------
        # F. Paired horizontal flip
        #
        # TRAIN only.
        # Same transformation for image and binary mask.
        # ----------------------------------------------------

        if self.augment:

            if torch.rand(1).item() < 0.5:

                image = TF.hflip(image)

                binary_mask = np.ascontiguousarray(

                    np.flip(
                        binary_mask,
                        axis=1
                    )
                )

        # ----------------------------------------------------
        # G. Convert image to tensor
        #
        # Shape: [3, H, W]
        # Range: [0, 1]
        #
        # No external ImageNet normalization.
        # Mask R-CNN performs internal normalization.
        # ----------------------------------------------------

        image_tensor = TF.to_tensor(
            image
        )

        # ----------------------------------------------------
        # H. Build Mask R-CNN target
        # ----------------------------------------------------

        target = build_instance_target(

            binary_mask=binary_mask,

            image_id=int(index)
        )

        # ----------------------------------------------------
        # I. Verify final image-mask dimensions
        # ----------------------------------------------------

        if tuple(
            image_tensor.shape[-2:]
        ) != tuple(
            target["masks"].shape[-2:]
        ):

            raise RuntimeError(

                f"Final image-mask mismatch: {filename}"
            )

        return image_tensor, target


# ============================================================
# 6. Instance segmentation collate function
#
# Images have variable dimensions.
# Return lists instead of stacking image tensors.
# ============================================================

def instance_collate_fn(batch):

    images, targets = zip(*batch)

    return list(images), list(targets)


# ============================================================
# 7. Instance segmentation DataLoader
# ============================================================

def get_instance_dataloader(
    split="train",
    batch_size=2,
    num_workers=0,
    seed=42,
    image_size=None
):

    split = split.lower()

    dataset = InstanceSegmentationDataset(

        split=split,

        augment=(split == "train"),

        image_size=image_size
    )

    generator = torch.Generator()

    generator.manual_seed(seed)

    loader = DataLoader(

        dataset,

        batch_size=batch_size,

        shuffle=(split == "train"),

        num_workers=num_workers,

        pin_memory=torch.cuda.is_available(),

        drop_last=False,

        collate_fn=instance_collate_fn,

        generator=generator
    )

    return loader
