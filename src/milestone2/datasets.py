
from pathlib import Path

import numpy as np
import pandas as pd

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


# ============================================================
# 1. Project paths and constants
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
IMAGES_DIR = DATA_DIR / "images"
MASKS_DIR = DATA_DIR / "annotations" / "trimaps"
SPLITS_DIR = PROJECT_ROOT / "splits"

MANIFEST_PATH = SPLITS_DIR / "dataset_manifest.csv"

NUM_CLASSES = 37
CLASSIFICATION_SIZE = 224
SEGMENTATION_SIZE = 256

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ============================================================
# 2. Load existing Milestone 1 splits
# ============================================================

def load_split(split):

    split = split.lower()

    if split not in ("train", "val", "test"):
        raise ValueError(f"Invalid split: {split}")

    manifest = pd.read_csv(MANIFEST_PATH)

    indices_path = SPLITS_DIR / f"{split}_indices.npy"

    indices = np.load(indices_path, allow_pickle=False)

    # Validate split indices
    if indices.ndim != 1 or len(indices) == 0:
        raise ValueError(f"Invalid indices shape for {split}")

    if not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("Split indices must be integers")

    if np.any(indices < 0) or np.any(indices >= len(manifest)):
        raise ValueError("Split indices are out of range")

    if len(np.unique(indices)) != len(indices):
        raise ValueError("Duplicate split indices found")

    # Select samples using the original ML1 indices
    samples = manifest.iloc[indices].reset_index(drop=True)

    # Verify consistency with the manifest
    if not samples["split"].eq(split.upper()).all():
        raise ValueError(
            f"{split} indices do not match the manifest"
        )

    return samples


# ============================================================
# 3. Classification transformations
# ============================================================

def get_classification_transform(split):

    split = split.lower()

    if split not in ("train", "val", "test"):
        raise ValueError(f"Invalid split: {split}")

    operations = [

        # Resize all images to 224 x 224
        transforms.Resize(
            (CLASSIFICATION_SIZE, CLASSIFICATION_SIZE),
            antialias=True
        )
    ]

    # Apply random augmentation to TRAIN only
    if split == "train":

        operations.append(
            transforms.RandomHorizontalFlip(p=0.5)
        )

    operations.extend([

        # Convert PIL image to float tensor in [0, 1]
        transforms.ToTensor(),

        # Apply ImageNet normalization
        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        )
    ])

    return transforms.Compose(operations)


# ============================================================
# 4. Classification Dataset
# ============================================================

class ClassificationDataset(Dataset):

    def __init__(self, split="train"):

        self.split = split.lower()

        # Load the corresponding ML1 split
        self.samples = load_split(self.split)

        # Select transformations
        self.transform = get_classification_transform(
            self.split
        )

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, index):

        # Get sample information
        row = self.samples.iloc[index]

        # Construct image path
        image_path = IMAGES_DIR / row["filename"]

        # Verify image existence
        if not image_path.is_file():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        # Read and preprocess the original image
        with Image.open(image_path) as image:

            image = image.convert("RGB")
            image = self.transform(image)

        # Convert original class IDs from 1-37 to 0-36
        label = int(row["class_id"]) - 1

        # Validate the class label
        if not 0 <= label < NUM_CLASSES:
            raise ValueError(
                f"Invalid class label: {label}"
            )

        return image, label


# ============================================================
# 5. Classification DataLoader
# ============================================================

import torch
from torch.utils.data import DataLoader


def get_classification_dataloader(
    split,
    batch_size=8,
    num_workers=0,
    seed=42
):

    split = split.lower()

    # Create the corresponding dataset
    dataset = ClassificationDataset(split)

    # Reproducible batch shuffling
    generator = torch.Generator()
    generator.manual_seed(seed)

    # Create DataLoader
    loader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        generator=generator
    )

    return loader
