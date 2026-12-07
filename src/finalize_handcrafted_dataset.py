from pathlib import Path
from dataclasses import asdict
from shutil import copy2

import json
import numpy as np
import pandas as pd

from src.handcrafted_pipeline import (
    PreprocessingConfig,
    get_handcrafted_feature_names
)

from src.extract_handcrafted_dataset import (
    extract_split,
    save_feature_dictionary
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

SPLIT_DIR = ROOT / "splits"

SELECTION_FILE = (
    ROOT / "results"
    / "preprocessing_experiments"
    / "best_preprocessing.json"
)

OUTPUT_DIR = (
    ROOT / "features"
    / "handcrafted_final"
)

FEATURE_SETS = (
    "colour",
    "lbp",
    "glcm",
    "hog",
    "pooled_hog",
    "all_handcrafted"
)


# ==================================================
# 2. LOAD SELECTED PREPROCESSING
# ==================================================

def load_selected_configuration():

    with open(
        SELECTION_FILE,
        encoding="utf-8"
    ) as file:

        selection = json.load(file)

    config = PreprocessingConfig(
        **selection["configuration"]
    )

    # Reconstruct path relative to project root
    # so the project remains portable
    name = (
        f"size{config.size}"
        f"_filter_{config.filter_type}"
        f"_contrast_{config.contrast_type}"
        f"_norm{int(config.normalize)}"
    )

    if config == PreprocessingConfig():

        source_dir = (
            ROOT / "features"
            / "handcrafted_baseline"
        )

    else:

        source_dir = (
            ROOT / "features"
            / "preprocessing_experiments"
            / name
        )

    with open(
        source_dir / "configuration.json",
        encoding="utf-8"
    ) as file:

        saved_config = json.load(file)

    assert saved_config == asdict(config)

    selection["feature_directory"] = source_dir.relative_to(ROOT).as_posix()
    return config, source_dir, selection


# ==================================================
# 3. REUSE TRAIN AND VAL FEATURES
# ==================================================

def copy_existing_features(source_dir):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for split in ["train", "val"]:

        print(f"\nReusing {split.upper()} features...")

        for feature_set in FEATURE_SETS:

            filename = (
                f"X_{split}_{feature_set}.npy"
            )

            copy2(
                source_dir / filename,
                OUTPUT_DIR / filename
            )

        for filename in [
            f"y_{split}.npy",
            f"{split}_samples.csv"
        ]:

            copy2(
                source_dir / filename,
                OUTPUT_DIR / filename
            )

    print("TRAIN and VAL features copied successfully.")


# ==================================================
# 4. VERIFY FINAL FEATURE MATRICES
# ==================================================

def verify_split(dataset, split, config):

    prefix = split.lower()

    indices = np.load(
        SPLIT_DIR / f"{prefix}_indices.npy"
    )

    expected_samples = dataset.iloc[
        indices
    ]

    saved_samples = pd.read_csv(
        OUTPUT_DIR / f"{prefix}_samples.csv"
    )

    labels = np.load(
        OUTPUT_DIR / f"y_{prefix}.npy"
    )

    assert expected_samples["split"].eq(
        split
    ).all()

    np.testing.assert_array_equal(
        saved_samples["filename"].to_numpy(),
        expected_samples["filename"].to_numpy()
    )

    np.testing.assert_array_equal(
        labels,
        expected_samples["class_id"].to_numpy()
    )

    np.testing.assert_array_equal(
        labels,
        saved_samples["class_id"].to_numpy()
    )

    assert len(np.unique(labels)) == 37

    names = get_handcrafted_feature_names(
        config.size
    )

    matrices = {}

    print(f"\n--- {split} VERIFICATION ---")

    for feature_set in FEATURE_SETS:

        matrix = np.load(
            OUTPUT_DIR
            / f"X_{prefix}_{feature_set}.npy"
        )

        expected_shape = (
            len(indices),
            len(names[feature_set])
        )

        assert matrix.shape == expected_shape

        assert matrix.dtype == np.float32

        assert np.all(np.isfinite(matrix))

        matrices[feature_set] = matrix

        print(
            f"{feature_set}: {matrix.shape}"
        )

    # Verify the combined feature vector
    offset = 0

    combined = matrices["all_handcrafted"]

    for feature_set in FEATURE_SETS[:-1]:

        matrix = matrices[feature_set]

        end = offset + matrix.shape[1]

        np.testing.assert_array_equal(
            combined[:, offset:end],
            matrix
        )

        offset = end

    assert offset == combined.shape[1]

    print("Labels:", labels.shape)

    print("Classes:", len(np.unique(labels)))

    print("Concatenation consistency: PASSED")

    print(f"{split} verification: PASSED")


# ==================================================
# 5. MAIN
# ==================================================

def main():

    config, source_dir, selection = (
        load_selected_configuration()
    )

    dataset = pd.read_csv(
        SPLIT_DIR / "dataset_manifest.csv"
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    marker = OUTPUT_DIR / "configuration.json"

    if marker.exists():

        marker.unlink()

    print("=" * 60)

    print("FINAL HANDCRAFTED DATASET")

    print("=" * 60)

    print("Selected configuration:", config)

    print(
        "Selected VAL accuracy:",
        selection["validation_accuracy_percent"]
    )

    # ------------------------------------------
    # Reuse existing TRAIN and VAL features
    # ------------------------------------------

    copy_existing_features(source_dir)

    verify_split(
        dataset, "TRAIN", config
    )

    verify_split(
        dataset, "VAL", config
    )

    # ------------------------------------------
    # Extract TEST features only
    # No classification or accuracy calculation
    # ------------------------------------------

    test_timing = extract_split(
        dataset,
        "TEST",
        config,
        OUTPUT_DIR
    )

    verify_split(
        dataset, "TEST", config
    )

    # ------------------------------------------
    # Save feature dictionary
    # ------------------------------------------

    save_feature_dictionary(
        config,
        OUTPUT_DIR
    )

    # ------------------------------------------
    # Save computational cost
    # ------------------------------------------

    with open(
        source_dir / "extraction_timing.json",
        encoding="utf-8"
    ) as file:

        existing_timing = json.load(file)

    all_timing = existing_timing + [
        test_timing
    ]

    with open(
        OUTPUT_DIR / "extraction_timing.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            all_timing,
            file,
            indent=4
        )

    # Save selection information
    with open(
        OUTPUT_DIR / "selection_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            selection,
            file,
            indent=4
        )

    # Save configuration after successful completion
    with open(
        marker,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            asdict(config),
            file,
            indent=4
        )

    print("\n" + "=" * 60)

    print("FINAL HANDCRAFTED DATASET COMPLETED")

    print("TRAIN: 2944 images")

    print("VAL: 736 images")

    print("TEST: 3669 images")

    print(
        "Features per image:",
        len(
            get_handcrafted_feature_names(
                config.size
            )["all_handcrafted"]
        )
    )

    print("TEST classification: NOT PERFORMED")

    print("Results saved to:", OUTPUT_DIR)

    print("=" * 60)


if __name__ == "__main__":

    main()
