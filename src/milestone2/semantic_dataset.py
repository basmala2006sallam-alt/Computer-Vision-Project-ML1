
from pathlib import Path

import numpy as np
import torch

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import functional as TF

from src.milestone2.datasets import (
    load_split,
    IMAGES_DIR,
    MASKS_DIR,
    IMAGENET_MEAN,
    IMAGENET_STD
)


IMAGE_SIZE = 256

NUM_SEGMENTATION_CLASSES = 3

CLASS_NAMES = [
    "Pet",
    "Background",
    "Border"
]


# ============================================================
# Semantic segmentation dataset
# ============================================================

class SemanticSegmentationDataset(Dataset):

    def __init__(self, split="train", augment=None):

        self.split = split.lower()

        self.samples = load_split(self.split)

        self.augment = (
            self.split == "train"
            if augment is None
            else augment
        )

        if self.split != "train" and self.augment:

            raise ValueError(
                "Augmentation is allowed on TRAIN only"
            )


    def __len__(self):

        return len(self.samples)


    def __getitem__(self, index):

        row = self.samples.iloc[index]

        filename = row["filename"]

        image_path = IMAGES_DIR / filename

        mask_path = (
            MASKS_DIR
            / f"{Path(filename).stem}.png"
        )

        # Verify files

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        if not mask_path.is_file():
            raise FileNotFoundError(mask_path)

        # Load original RGB image and trimap

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        with Image.open(mask_path) as source:
            mask = source.copy()

        if image.size != mask.size:

            raise ValueError(
                f"Image/mask size mismatch: {filename}"
            )

        # Verify original mask values

        original_mask = np.asarray(mask)

        if original_mask.ndim != 2:

            raise ValueError(
                f"Invalid mask dimensions: {filename}"
            )

        values = np.unique(original_mask)

        if not np.isin(values, [1, 2, 3]).all():

            raise ValueError(
                f"Invalid mask values {values}: {filename}"
            )

        # Resize image using bilinear interpolation

        image = image.resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            resample=Image.Resampling.BILINEAR
        )

        # Resize mask using nearest-neighbor interpolation

        mask = mask.resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            resample=Image.Resampling.NEAREST
        )

        # Apply identical augmentation to image and mask

        if self.augment:

            if torch.rand(1).item() < 0.5:

                image = TF.hflip(image)

                mask = TF.hflip(mask)

        # Normalize image using ImageNet statistics

        image = TF.to_tensor(image)

        image = TF.normalize(
            image,
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        )

        # Convert labels from 1,2,3 to 0,1,2

        mask = np.array(mask, dtype=np.int64) - 1

        mask = torch.from_numpy(mask).long()

        # Validate final tensors

        assert image.shape == (3, 256, 256)

        assert mask.shape == (256, 256)

        assert mask.min().item() >= 0

        assert mask.max().item() < 3

        return image, mask


# ============================================================
# Semantic segmentation DataLoader
# ============================================================

def get_semantic_dataloader(
    split="train",
    batch_size=4,
    num_workers=0,
    seed=42
):

    split = split.lower()

    dataset = SemanticSegmentationDataset(split)

    generator = torch.Generator().manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        generator=generator
    )
