from pathlib import Path
import numpy as np
import pandas as pd
import json
from sklearn.model_selection import train_test_split

# Project paths
ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
IMAGES_DIR = DATA_DIR / "images"
ANNOTATIONS_DIR = DATA_DIR / "annotations"
SPLITS_DIR = ROOT / "splits"

# Splitting settings
VAL_RATIO = 0.20
RANDOM_SEED = 42

def read_annotations(filename):

    df = pd.read_csv(
        ANNOTATIONS_DIR / filename,
        sep=r"\s+",
        header=None,
        comment="#",
        names=[
            "image_name",
            "class_id",
            "species_id",
            "breed_id"
        ]
    )

    df["filename"] = df["image_name"] + ".jpg"

    df["breed"] = df["image_name"].apply(
        lambda name: name.rsplit("_", 1)[0]
    )

    return df

# Read the official annotation files
trainval_df = read_annotations("trainval.txt")
test_df = read_annotations("test.txt")

print("Official trainval:", len(trainval_df))
print("Official test:", len(test_df))

# Create one master dataset table
dataset = pd.concat(
    [trainval_df, test_df],
    ignore_index=True
)

print("Total annotated images:", len(dataset))
print("Number of breeds:", dataset["class_id"].nunique())

print("\nFirst five rows:")
print(dataset.head().to_string(index=False))

# Verify official dataset sizes
assert len(trainval_df) == 3680
assert len(test_df) == 3669
assert dataset["class_id"].nunique() == 37

# Check for duplicate image names
assert dataset["filename"].is_unique, "Duplicate images found!"

# Check that every annotated image exists
missing_images = [
    name for name in dataset["filename"]
    if not (IMAGES_DIR / name).is_file()
]

print("\nMissing images:", len(missing_images))

assert len(missing_images) == 0, missing_images

# Check additional JPG files
all_images = {
    path.name for path in IMAGES_DIR.glob("*.jpg")
}

official_images = set(dataset["filename"])

extra_images = all_images - official_images

print("JPG files on disk:", len(all_images))
print("Extra unlisted images:", len(extra_images))

print("\nDataset integrity checks passed!")

# Indices of the official trainval images
trainval_indices = np.arange(len(trainval_df))

# Split trainval into TRAIN and VAL
train_indices, val_indices = train_test_split(
    trainval_indices,
    test_size=VAL_RATIO,
    random_state=RANDOM_SEED,
    shuffle=True,
    stratify=trainval_df["class_id"]
)

# Keep the official TEST unchanged
test_indices = np.arange(
    len(trainval_df),
    len(dataset)
)

# Keep a stable order inside each split
train_indices = np.sort(train_indices)
val_indices = np.sort(val_indices)

print("\nFinal dataset splits:")
print("TRAIN:", len(train_indices))
print("VAL:", len(val_indices))
print("TEST:", len(test_indices))

# Verify split sizes
assert len(train_indices) == 2944
assert len(val_indices) == 736
assert len(test_indices) == 3669

# Check that splits do not overlap
assert not set(train_indices) & set(val_indices)
assert not set(train_indices) & set(test_indices)
assert not set(val_indices) & set(test_indices)

# Check that all official images are included
all_indices = (
    set(train_indices)
    | set(val_indices)
    | set(test_indices)
)

assert all_indices == set(range(len(dataset)))

# Check that all breeds exist in every split
for indices in [train_indices, val_indices, test_indices]:
    assert dataset.iloc[indices]["class_id"].nunique() == 37

print("\nAll splitting checks passed!")

# Assign split names to the master table
dataset["split"] = ""

dataset.loc[train_indices, "split"] = "TRAIN"
dataset.loc[val_indices, "split"] = "VAL"
dataset.loc[test_indices, "split"] = "TEST"

# Count images per breed in each split
distribution = pd.crosstab(
    dataset["breed"],
    dataset["split"]
)

distribution = distribution[["TRAIN", "VAL", "TEST"]]

distribution["TOTAL"] = distribution.sum(axis=1)

print("\nImages per breed:")
print(distribution.to_string())

print("\nTotal images per split:")
print(distribution.sum())

# Create splits folder if needed
SPLITS_DIR.mkdir(parents=True, exist_ok=True)

# Save split indices
np.save(SPLITS_DIR / "train_indices.npy", train_indices)
np.save(SPLITS_DIR / "val_indices.npy", val_indices)
np.save(SPLITS_DIR / "test_indices.npy", test_indices)

# Save the master dataset table
dataset.to_csv(
    SPLITS_DIR / "dataset_manifest.csv",
    index=False
)

# Save breed distribution
distribution.to_csv(
    SPLITS_DIR / "breed_distribution.csv"
)

# Save splitting configuration
metadata = {
    "method": "stratified_random_split",
    "stratified_by": "class_id",
    "random_seed": RANDOM_SEED,
    "train_ratio_of_trainval": 0.80,
    "val_ratio_of_trainval": VAL_RATIO,
    "train_size": len(train_indices),
    "val_size": len(val_indices),
    "test_size": len(test_indices),
    "number_of_breeds": 37,
    "official_test_unchanged": True,
    "index_reference": "dataset_manifest.csv rows, zero-based"
}

with open(
    SPLITS_DIR / "split_metadata.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(metadata, file, indent=4)

print("\nDataset splits saved successfully!")
print("Saved files location:", SPLITS_DIR)
