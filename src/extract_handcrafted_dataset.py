from pathlib import Path
from time import perf_counter
from dataclasses import asdict

import json
import cv2
import numpy as np
import pandas as pd

from src.handcrafted_pipeline import (
    PreprocessingConfig,
    preprocess_image,
    extract_handcrafted_features,
    get_handcrafted_feature_names
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = ROOT / "data" / "images"

SPLIT_DIR = ROOT / "splits"

OUTPUT_DIR = (
    ROOT / "features" / "handcrafted_baseline"
)

CONFIG = PreprocessingConfig(
    size=128,
    filter_type="none",
    contrast_type="none",
    normalize=False
)

FEATURE_SETS = (
    "colour",
    "lbp",
    "glcm",
    "hog",
    "pooled_hog"
)


# ==================================================
# 2. EXTRACT ONE DATASET SPLIT
# ==================================================

def extract_split(
    dataset,
    split_name,
    config,
    output_dir
):

    names = get_handcrafted_feature_names(
        config.size
    )

    # Load existing split indices
    indices = np.load(
        SPLIT_DIR / f"{split_name.lower()}_indices.npy"
    )

    samples = dataset.iloc[
        indices
    ].reset_index(drop=True)

    if not samples["split"].eq(split_name).all():
        raise ValueError("Dataset split mismatch")

    number_of_images = len(samples)

    # Allocate a matrix for each descriptor
    matrices = {
        key: np.empty(
            (number_of_images, len(feature_names)),
            dtype=np.float32
        )
        for key, feature_names in names.items()
    }

    labels = samples["class_id"].to_numpy(
        dtype=np.int32
    )

    preprocessing_time = 0.0

    extraction_time = 0.0

    total_start = perf_counter()

    print("\n" + "=" * 60)

    print("Processing:", split_name)

    print("Number of images:", number_of_images)

    print("Configuration:", config)

    print("=" * 60)

    # Process all images
    for i, sample in samples.iterrows():

        image_path = IMAGE_DIR / sample["filename"]

        image_bgr = cv2.imread(
            str(image_path)
        )

        if image_bgr is None:

            raise ValueError(
                f"Cannot read image: {image_path}"
            )

        # ------------------------------------------
        # Preprocessing
        # ------------------------------------------

        start = perf_counter()

        image_rgb = cv2.cvtColor(
            image_bgr,
            cv2.COLOR_BGR2RGB
        )

        processed = preprocess_image(
            image_rgb,
            config
        )

        preprocessing_time += (
            perf_counter() - start
        )

        # ------------------------------------------
        # Feature extraction
        # ------------------------------------------

        start = perf_counter()

        features = extract_handcrafted_features(
            processed
        )

        extraction_time += (
            perf_counter() - start
        )

        # ------------------------------------------
        # Store feature vectors
        # ------------------------------------------

        for key, vector in features.items():

            if vector.shape != (len(names[key]),):

                raise ValueError(
                    f"Invalid feature shape: {key}"
                )

            if not np.all(np.isfinite(vector)):

                raise ValueError(
                    f"Invalid features: {image_path}"
                )

            matrices[key][i] = vector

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
    # 3. SAVE MATRICES
    # ==================================================

    prefix = split_name.lower()

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n--- FEATURE MATRICES ---")

    matrix_information = {}

    for key, matrix in matrices.items():

        assert np.all(np.isfinite(matrix))

        file_path = (
            output_dir
            / f"X_{prefix}_{key}.npy"
        )

        np.save(
            file_path,
            matrix
        )

        print(f"{key}: {matrix.shape}")

        matrix_information[key] = {

            "shape": list(matrix.shape),

            "number_of_features": matrix.shape[1],

            "memory_bytes": matrix.nbytes

        }

    # Save labels
    np.save(
        output_dir / f"y_{prefix}.npy",
        labels
    )

    # Save exact image order
    samples[
        ["filename", "breed", "class_id"]
    ].to_csv(
        output_dir / f"{prefix}_samples.csv",
        index=False
    )

    # ==================================================
    # 4. RECORD COMPUTATIONAL COST
    # ==================================================

    timing = {

        "split": split_name,

        "number_of_images": number_of_images,

        "number_of_classes":
            int(len(np.unique(labels))),

        "preprocessing_total_seconds":
            preprocessing_time,

        "extraction_total_seconds":
            extraction_time,

        "total_wall_seconds":
            total_time,

        "preprocessing_ms_per_image":
            1000 * preprocessing_time
            / number_of_images,

        "extraction_ms_per_image":
            1000 * extraction_time
            / number_of_images,

        "feature_sets": matrix_information

    }

    print("\n--- RESULTS ---")

    print("Labels shape:", labels.shape)

    print(
        "Number of classes:",
        len(np.unique(labels))
    )

    print(
        "Preprocessing time per image:",
        f"{timing['preprocessing_ms_per_image']:.4f} ms"
    )

    print(
        "Extraction time per image:",
        f"{timing['extraction_ms_per_image']:.4f} ms"
    )

    print(
        "Combined feature matrix memory:",
        f"{matrices['all_handcrafted'].nbytes / 1024**2:.4f} MiB"
    )

    return timing


# ==================================================
# 5. FEATURE COMPUTATION DESCRIPTIONS
# ==================================================

def describe_feature(feature_set, name):

    if feature_set == "colour":

        parts = name.split("_")

        channel = parts[1]

        if "hist" in parts:

            value_range = 180 if channel == "H" else 256

            bin_index = int(parts[-1])

            return (
                f"Channel {channel}: fraction of pixels "
                f"with floor(pixel * 16 / {value_range}) "
                f"equal to {bin_index}"
            )

        statistic = parts[-1]

        descriptions = {

            "mean":
                "Population mean",

            "std":
                "Population standard deviation",

            "skewness":
                "Third standardized central moment; "
                "zero for constant channels",

            "kurtosis":
                "Fourth standardized central moment "
                "(Pearson); zero for constant channels"
        }

        return (
            f"Channel {channel}: "
            + descriptions[statistic]
        )

    if feature_set == "lbp":

        return (
            f"{name}: relative frequency of the "
            "specified rotation-invariant uniform LBP "
            "code in the full valid LBP map or "
            "specified grid cell. "
            "R=1, P=8, grid=4x4; circular bilinear "
            "sampling; valid borders only; "
            "each histogram is L1-normalized."
        )

    if feature_set == "glcm":

        return (
            f"{name}: specified GLCM statistic "
            "using 16 quantized grayscale levels; "
            "symmetric probability-normalized matrix; "
            "distance in grid steps and angle given "
            "in feature name. Energy is sqrt(ASM), "
            "entropy uses log2, and correlation "
            "is set to 1 for zero variance."
        )

    if feature_set == "hog":

        return (
            f"{name}: specified orientation-bin "
            "component at the given block and cell "
            "position; 8x8 pixel cells, 2x2 cell blocks, "
            "stride one cell, 9 unsigned orientation "
            "bins, orientation interpolation, "
            "central differences and L2-Hys normalization."
        )

    if feature_set == "pooled_hog":

        return (
            f"{name}: mean of the corresponding "
            "L2-Hys normalized HOG block component "
            "over all spatial block positions."
        )

    raise ValueError("Unknown feature set")


# ==================================================
# 6. SAVE FEATURE DICTIONARY
# ==================================================

def save_feature_dictionary(config, output_dir):

    names = get_handcrafted_feature_names(
        config.size
    )

    dictionary = []

    global_index = 0

    preprocessing_metadata = {

        **asdict(config),

        "resize_method": "custom bilinear",

        "execution_order": [
            "resize",
            "filter",
            "contrast",
            "normalization"
        ],

        "filter_kernel_size": (
            3 if config.filter_type != "none"
            else None
        ),

        "gaussian_sigma": (
            1.0 if config.filter_type == "gaussian"
            else None
        ),

        "normalization_target_mean": (
            128.0 if config.normalize else None
        ),

        "normalization_target_std": (
            50.0 if config.normalize else None
        )
    }

    for feature_set in FEATURE_SETS:

        for local_index, name in enumerate(
            names[feature_set]
        ):

            dictionary.append({

                "index": global_index,

                "feature_set_index": local_index,

                "name": name,

                "method": "Method 1 - Handcrafted",

                "feature_set": feature_set,

                "computation": describe_feature(
                    feature_set,
                    name
                ),

                "preprocessing":
                    preprocessing_metadata,

                "resolution": [
                    config.size,
                    config.size
                ]
            })

            global_index += 1

    assert global_index == len(
        names["all_handcrafted"]
    )

    with open(
        output_dir / "feature_dictionary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            dictionary,
            file,
            indent=4
        )

    print(
        "\nFeature dictionary entries:",
        global_index
    )


# ==================================================
# 7. MAIN
# ==================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    dataset = pd.read_csv(
        SPLIT_DIR / "dataset_manifest.csv"
    )

    print("=" * 60)

    print("ALL HANDCRAFTED FEATURE EXTRACTION")

    print("=" * 60)

    # TRAIN and VAL only
    train_timing = extract_split(
        dataset,
        "TRAIN",
        CONFIG,
        OUTPUT_DIR
    )

    val_timing = extract_split(
        dataset,
        "VAL",
        CONFIG,
        OUTPUT_DIR
    )

    # Save complete feature dictionary
    save_feature_dictionary(
        CONFIG,
        OUTPUT_DIR
    )

    # Save computational costs
    with open(
        OUTPUT_DIR / "extraction_timing.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            [train_timing, val_timing],
            file,
            indent=4
        )

    # Save experiment configuration
    with open(
        OUTPUT_DIR / "configuration.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            asdict(CONFIG),
            file,
            indent=4
        )

    print("\n" + "=" * 60)

    print("HANDCRAFTED FEATURE EXTRACTION COMPLETED")

    print("Results saved to:", OUTPUT_DIR)

    print("=" * 60)


if __name__ == "__main__":

    main()
