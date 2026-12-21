
import numpy as np
import pandas as pd
import torch

from src.milestone2.datasets import (
    ClassificationDataset,
    SPLITS_DIR,
    NUM_CLASSES
)


EXPECTED_COUNTS = {
    "train": 2944,
    "val": 736,
    "test": 3669
}


def verify_splits():

    print("\n--- Split Integrity Check ---")

    manifest = pd.read_csv(
        SPLITS_DIR / "dataset_manifest.csv"
    )

    train = set(np.load(
        SPLITS_DIR / "train_indices.npy"
    ).tolist())

    val = set(np.load(
        SPLITS_DIR / "val_indices.npy"
    ).tolist())

    test = set(np.load(
        SPLITS_DIR / "test_indices.npy"
    ).tolist())

    assert len(train & val) == 0
    assert len(train & test) == 0
    assert len(val & test) == 0

    assert train | val | test == set(range(len(manifest)))

    assert manifest["image_name"].is_unique
    assert manifest["filename"].is_unique

    print("TRAIN-VAL overlap: 0")
    print("TRAIN-TEST overlap: 0")
    print("VAL-TEST overlap: 0")
    print("Full dataset coverage: PASS")
    print("Unique image names: PASS")
    print("Split integrity: PASS")


def verify_dataset(split):

    print(f"\n--- Checking {split.upper()} ---")

    dataset = ClassificationDataset(split)

    assert len(dataset) == EXPECTED_COUNTS[split]

    errors = []
    classes = set()

    for i in range(len(dataset)):

        try:

            image, label = dataset[i]

            assert image.shape == (3, 224, 224)
            assert image.dtype == torch.float32
            assert torch.isfinite(image).all().item()
            assert 0 <= label < NUM_CLASSES

            classes.add(label)

        except Exception as error:

            errors.append((i, repr(error)))

        if (i + 1) % 500 == 0 or i + 1 == len(dataset):

            print(f"Checked {i + 1}/{len(dataset)} images")

    print(f"Total images: {len(dataset)}")
    print(f"Valid images: {len(dataset) - len(errors)}")
    print(f"Errors: {len(errors)}")
    print(f"Unique classes: {len(classes)}")

    if errors:

        for error in errors[:10]:
            print(error)

        raise RuntimeError(
            f"{split} dataset verification failed"
        )

    assert len(classes) == NUM_CLASSES

    print(f"{split.upper()} dataset: PASS")


def main():

    torch.manual_seed(42)

    verify_splits()

    for split in ("train", "val", "test"):
        verify_dataset(split)

    print("\n================================")
    print("ALL DATASET CHECKS PASSED")
    print("================================")


if __name__ == "__main__":

    main()
