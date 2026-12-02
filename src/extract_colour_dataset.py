from pathlib import Path
from time import perf_counter
import json

import cv2
import numpy as np
import pandas as pd

from src.preprocessing import resize_bilinear

from src.colour_features import (
    extract_colour_features,
    get_colour_feature_names
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = ROOT / "data" / "images"

SPLIT_DIR = ROOT / "splits"

OUTPUT_DIR = ROOT / "features" / "colour_baseline"

IMAGE_SIZE = 128

BINS = 16

FEATURE_NAMES = get_colour_feature_names(BINS)

FEATURE_COUNT = len(FEATURE_NAMES)

PREPROCESSING = {
    "resize_method": "bilinear_from_scratch",
    "filter": "none",
    "contrast": "none",
    "intensity_normalization": False
}


# ==================================================
# 2. FEATURE EXTRACTION FOR ONE SPLIT
# ==================================================

def extract_split(dataset, split_name):

    # Load saved split indices
    indices = np.load(
        SPLIT_DIR / f"{split_name.lower()}_indices.npy"
    )

    # Select images using the original saved split
    samples = dataset.iloc[indices].reset_index(drop=True)

    # Verify the split
    if not samples["split"].eq(split_name).all():
        raise ValueError("Dataset split mismatch")

    number_of_images = len(samples)

    # Allocate feature matrix
    X = np.zeros(
        (number_of_images, FEATURE_COUNT),
        dtype=np.float32
    )

    # Ground-truth labels
    y = samples["class_id"].to_numpy(
        dtype=np.int32
    )

    preprocessing_time = 0.0

    extraction_time = 0.0

    total_start = perf_counter()

    print("\n" + "=" * 55)
    print("Processing:", split_name)
    print("Number of images:", number_of_images)
    print("=" * 55)

    # Process one image at a time
    for i, sample in samples.iterrows():

        image_path = IMAGE_DIR / sample["filename"]

        # Read original image
        image_bgr = cv2.imread(str(image_path))

        if image_bgr is None:
            raise ValueError(
                f"Cannot read image: {image_path}"
            )

        # ------------------------------------------
        # Preprocessing
        # ------------------------------------------

        start = perf_counter()

        image_rgb = cv2.cvtColor(
            image_bgr, cv2.COLOR_BGR2RGB
        )

        image = resize_bilinear(
            image_rgb,
            IMAGE_SIZE,
            IMAGE_SIZE
        )

        preprocessing_time += perf_counter() - start

        # ------------------------------------------
        # Colour feature extraction
        # ------------------------------------------

        start = perf_counter()

        features = extract_colour_features(
            image,
            bins=BINS
        )

        extraction_time += perf_counter() - start

        # Verify extracted features
        if features.shape != (FEATURE_COUNT,):

            raise ValueError(
                f"Invalid feature shape: {image_path}"
            )

        if not np.all(np.isfinite(features)):

            raise ValueError(
                f"Non-finite features: {image_path}"
            )

        # Store feature vector in the matrix
        X[i] = features

        # Display progress
        if (
            (i + 1) % 200 == 0
            or (i + 1) == number_of_images
        ):

            print(
                f"{i + 1}/{number_of_images} "
                "images processed"
            )

    total_time = perf_counter() - total_start

    # ==================================================
    # 3. VERIFY FINAL FEATURE MATRIX
    # ==================================================

    assert X.shape == (
        number_of_images, FEATURE_COUNT
    )

    assert y.shape == (number_of_images,)

    assert np.all(np.isfinite(X))

    # Check all four histogram groups
    for j in range(4):

        first = 24 + j * BINS

        last = first + BINS

        histogram_sums = X[:, first:last].sum(axis=1)

        assert np.allclose(
            histogram_sums, 1.0
        )

    # ==================================================
    # 4. SAVE FEATURES AND LABELS
    # ==================================================

    prefix = split_name.lower()

    np.save(
        OUTPUT_DIR / f"X_{prefix}.npy",
        X
    )

    np.save(
        OUTPUT_DIR / f"y_{prefix}.npy",
        y
    )

    # Keep the exact image order for traceability
    samples[
        ["filename", "breed", "class_id"]
    ].to_csv(
        OUTPUT_DIR / f"{prefix}_samples.csv",
        index=False
    )

    # Record computational cost
    timing = {
        "split": split_name,
        "number_of_images": number_of_images,
        "number_of_features": FEATURE_COUNT,
        "preprocessing_total_seconds":
            preprocessing_time,
        "extraction_total_seconds":
            extraction_time,
        "total_wall_seconds":
            total_time,
        "preprocessing_ms_per_image":
            1000 * preprocessing_time / number_of_images,
        "extraction_ms_per_image":
            1000 * extraction_time / number_of_images,
        "feature_matrix_bytes":
            X.nbytes
    }

    print("\n--- RESULTS ---")

    print("Feature matrix shape:", X.shape)

    print("Labels shape:", y.shape)

    print("Number of classes:", len(np.unique(y)))

    print("Feature dtype:", X.dtype)

    print(
        "Preprocessing time per image:",
        f"{timing['preprocessing_ms_per_image']:.4f} ms"
    )

    print(
        "Extraction time per image:",
        f"{timing['extraction_ms_per_image']:.4f} ms"
    )

    print(
        "Feature matrix memory:",
        f"{X.nbytes / 1024 ** 2:.4f} MiB"
    )

    return timing


# ==================================================
# 5. CREATE FEATURE DICTIONARY
# ==================================================

def save_feature_dictionary():

    statistics_computations = {
        "mean":
            "Population mean of channel pixel values",
        "std":
            "Population standard deviation",
        "skewness":
            "Third standardized central moment; "
            "zero for constant channels",
        "kurtosis":
            "Fourth standardized central moment "
            "(Pearson kurtosis); "
            "zero for constant channels"
    }

    feature_dictionary = []

    for index, name in enumerate(FEATURE_NAMES):

        parts = name.split("_")

        channel = parts[1]

        # Histogram feature
        if "hist" in parts:

            bin_index = int(parts[-1])

            value_range = (
                180 if channel == "H" else 256
            )

            computation = (
                f"Fraction of pixels satisfying "
                f"floor(pixel * {BINS} / "
                f"{value_range}) = {bin_index}"
            )

        # Statistical feature
        else:

            statistic = parts[-1]

            computation = statistics_computations[
                statistic
            ]

        feature_dictionary.append({
            "index": index,
            "name": name,
            "method": "Method 1 - Handcrafted",
            "family": "Colour",
            "channel": channel,
            "computation": computation,
            "preprocessing": PREPROCESSING,
            "resolution": [IMAGE_SIZE, IMAGE_SIZE]
        })

    dictionary_path = (
        OUTPUT_DIR / "feature_dictionary.json"
    )

    with open(
        dictionary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            feature_dictionary,
            file,
            indent=4
        )

    print("\nFeature dictionary saved:")
    print(dictionary_path)


# ==================================================
# 6. MAIN
# ==================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    dataset = pd.read_csv(
        SPLIT_DIR / "dataset_manifest.csv"
    )

    print("Colour Feature Extraction")

    print("Image size:", IMAGE_SIZE)

    print("Histogram bins:", BINS)

    print("Features per image:", FEATURE_COUNT)

    # Extract TRAIN features
    train_timing = extract_split(
        dataset, "TRAIN"
    )

    # Extract VAL features
    val_timing = extract_split(
        dataset, "VAL"
    )

    # Save feature descriptions
    save_feature_dictionary()

    # Save extraction timing
    timing_path = (
        OUTPUT_DIR / "extraction_timing.json"
    )

    with open(
        timing_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            [train_timing, val_timing],
            file,
            indent=4
        )

    print("\n" + "=" * 55)

    print("COLOUR FEATURE EXTRACTION COMPLETED")

    print("Results saved to:", OUTPUT_DIR)

    print("=" * 55)


if __name__ == "__main__":

    main()

