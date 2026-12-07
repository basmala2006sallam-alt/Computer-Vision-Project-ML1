from pathlib import Path
from time import perf_counter

import json
import numpy as np
import pandas as pd


# ==================================================
# 1. PATHS AND CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

SPLIT_DIR = ROOT / "splits"

FEATURES_DIR = ROOT / "features"

OUTPUT_DIR = FEATURES_DIR / "all_final"

METHODS = {

    "handcrafted": {
        "folder": FEATURES_DIR / "handcrafted_final",
        "suffix": "_all_handcrafted",
        "feature_count": 2098
    },

    "backbone": {
        "folder": FEATURES_DIR / "backbone_final",
        "suffix": "",
        "feature_count": 768
    },

    "bovw": {
        "folder": FEATURES_DIR / "bovw_final",
        "suffix": "",
        "feature_count": int(np.load(FEATURES_DIR / "bovw_final" / "X_train.npy", mmap_mode="r").shape[1])
    }
}

EXPECTED_IMAGES = {

    "TRAIN": 2944,

    "VAL": 736,

    "TEST": 3669
}

TOTAL_FEATURES = sum(
    method["feature_count"]
    for method in METHODS.values()
)


# ==================================================
# 2. JSON HELPERS
# ==================================================

def load_json(path):

    with open(
        path,
        encoding="utf-8"
    ) as file:

        return json.load(file)


def save_json(path, data):

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4
        )


# ==================================================
# 3. COMBINE ONE DATASET SPLIT
# ==================================================

def combine_split(dataset, split):

    prefix = split.lower()

    indices = np.load(
        SPLIT_DIR / f"{prefix}_indices.npy"
    )

    samples = dataset.iloc[
        indices
    ].reset_index(drop=True)

    labels = samples["class_id"].to_numpy(
        dtype=np.int32
    )

    assert len(samples) == EXPECTED_IMAGES[split]

    assert samples["split"].eq(split).all()

    assert len(np.unique(labels)) == 37

    matrices = []

    matrix_information = {}

    print("\n" + "=" * 60)

    print("COMBINING:", split)

    print("Number of images:", len(samples))

    print("=" * 60)

    # ------------------------------------------
    # Load feature matrices from all methods
    # ------------------------------------------

    for method_name, method in METHODS.items():

        folder = method["folder"]

        suffix = method["suffix"]

        expected_count = method["feature_count"]

        matrix = np.load(
            folder / f"X_{prefix}{suffix}.npy"
        )

        method_labels = np.load(
            folder / f"y_{prefix}.npy"
        )

        method_samples = pd.read_csv(
            folder / f"{prefix}_samples.csv"
        )

        # Verify image order
        np.testing.assert_array_equal(
            samples["filename"].to_numpy(),
            method_samples["filename"].to_numpy()
        )

        # Verify labels
        np.testing.assert_array_equal(
            labels,
            method_labels
        )

        np.testing.assert_array_equal(
            labels,
            method_samples["class_id"].to_numpy()
        )

        # Verify feature matrix
        assert matrix.shape == (
            len(samples),
            expected_count
        )

        assert matrix.dtype == np.float32

        assert np.all(np.isfinite(matrix))

        matrices.append(matrix)

        matrix_information[method_name] = {

            "shape": list(matrix.shape),

            "number_of_features":
                int(matrix.shape[1]),

            "memory_bytes":
                int(matrix.nbytes)
        }

        print(
            f"{method_name}: {matrix.shape}"
        )

        print(
            f"{method_name} alignment: PASSED"
        )

    # ------------------------------------------
    # Concatenate feature matrices
    # ------------------------------------------

    start = perf_counter()

    combined = np.concatenate(
        matrices,
        axis=1
    )

    concatenation_time = (
        perf_counter() - start
    )

    assert combined.shape == (
        len(samples),
        TOTAL_FEATURES
    )

    assert combined.dtype == np.float32

    assert np.all(np.isfinite(combined))

    # ------------------------------------------
    # Verify concatenation
    # ------------------------------------------

    offset = 0

    for matrix in matrices:

        end = offset + matrix.shape[1]

        np.testing.assert_array_equal(
            combined[:, offset:end],
            matrix
        )

        offset = end

    assert offset == TOTAL_FEATURES

    # ------------------------------------------
    # Save raw combined features
    # ------------------------------------------

    np.save(
        OUTPUT_DIR / f"X_{prefix}.npy",
        combined
    )

    np.save(
        OUTPUT_DIR / f"y_{prefix}.npy",
        labels
    )

    samples[[
        "filename",
        "breed",
        "class_id"
    ]].to_csv(
        OUTPUT_DIR / f"{prefix}_samples.csv",
        index=False
    )

    # ------------------------------------------
    # Collect existing extraction timings
    # ------------------------------------------

    method_timings = {}

    for method_name, method in METHODS.items():

        timings = load_json(
            method["folder"] / "extraction_timing.json"
        )

        matching = [
            entry for entry in timings
            if entry["split"] == split
        ]

        assert len(matching) == 1

        timing = matching[0]

        assert timing["number_of_images"] == len(samples)

        method_timings[method_name] = {

            "preprocessing_ms_per_image":
                timing["preprocessing_ms_per_image"],

            "extraction_ms_per_image":
                timing["extraction_ms_per_image"]
        }

    total_preprocessing_ms = sum(

        entry["preprocessing_ms_per_image"]

        for entry in method_timings.values()
    )

    total_extraction_ms = sum(

        entry["extraction_ms_per_image"]

        for entry in method_timings.values()
    )

    timing_summary = {

        "split": split,

        "number_of_images": len(samples),

        "number_of_features": TOTAL_FEATURES,

        "methods": matrix_information,

        "method_timings": method_timings,

        "summed_preprocessing_ms_per_image":
            total_preprocessing_ms,

        "summed_extraction_ms_per_image":
            total_extraction_ms,

        "concatenation_total_seconds":
            concatenation_time,

        "concatenation_ms_per_image":
            1000 * concatenation_time / len(samples),

        "combined_matrix_bytes":
            int(combined.nbytes),

        "timing_note":
            "Extraction and preprocessing times are "
            "summed from the previously measured methods, "
            "not measured as a single end-to-end run."
    }

    print("\n--- COMBINED RESULTS ---")

    print("ALL feature matrix:", combined.shape)

    print("Labels:", labels.shape)

    print("Classes:", len(np.unique(labels)))

    print(
        "Memory:",
        f"{combined.nbytes / 1024**2:.4f} MiB"
    )

    print(
        "Concatenation time:",
        f"{concatenation_time:.6f} seconds"
    )

    print("Concatenation consistency: PASSED")

    print(f"{split} verification: PASSED")

    return timing_summary


# ==================================================
# 4. COMBINE FEATURE DICTIONARIES
# ==================================================

def combine_feature_dictionaries():

    combined_dictionary = []

    feature_ranges = []

    offset = 0

    for method_name, method in METHODS.items():

        dictionary = load_json(
            method["folder"]
            / "feature_dictionary.json"
        )

        expected_count = method["feature_count"]

        assert len(dictionary) == expected_count

        indices = [
            entry["index"]
            for entry in dictionary
        ]

        assert indices == list(
            range(expected_count)
        )

        start_index = offset

        for local_index, entry in enumerate(dictionary):

            new_entry = entry.copy()

            # Preserve original index
            new_entry["method_local_index"] = (
                local_index
            )

            # Assign global index in ALL
            new_entry["index"] = offset

            new_entry["source_method"] = (
                method_name
            )

            new_entry["source_dictionary"] = (
                str(
                    (
                        method["folder"]
                        / "feature_dictionary.json"
                    ).relative_to(ROOT)
                ).replace("\\", "/")
            )

            if method_name == "bovw":

                new_entry["vocabulary_file"] = (
                    "features/bovw_final/vocabulary.npy"
                )

            combined_dictionary.append(new_entry)

            offset += 1

        feature_ranges.append({

            "method": method_name,

            "start_index": start_index,

            "end_index": offset - 1,

            "number_of_features": expected_count
        })

    assert len(combined_dictionary) == TOTAL_FEATURES

    assert [
        entry["index"]
        for entry in combined_dictionary
    ] == list(range(TOTAL_FEATURES))

    names = [
        entry["name"]
        for entry in combined_dictionary
    ]

    assert len(names) == len(set(names))

    save_json(
        OUTPUT_DIR / "feature_dictionary.json",
        combined_dictionary
    )

    save_json(
        OUTPUT_DIR / "feature_ranges.json",
        feature_ranges
    )

    print("\n--- FEATURE DICTIONARY ---")

    print(
        "Dictionary entries:",
        len(combined_dictionary)
    )

    print(
        "Unique feature names:",
        len(set(names))
    )

    print(
        pd.DataFrame(
            feature_ranges
        ).to_string(index=False)
    )

    return feature_ranges


# ==================================================
# 5. MAIN
# ==================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    marker = OUTPUT_DIR / "configuration.json"

    if marker.exists():

        marker.unlink()

    dataset = pd.read_csv(
        SPLIT_DIR / "dataset_manifest.csv"
    )

    print("=" * 60)

    print("COMBINE ALL THREE FEATURE EXTRACTION METHODS")

    print("=" * 60)

    print("Handcrafted features: 2098")

    print("Backbone features: 768")

    print("BoVW features:", METHODS["bovw"]["feature_count"])

    print("Total features:", TOTAL_FEATURES)

    # ------------------------------------------
    # Combine all three dataset splits
    # ------------------------------------------

    timings = []

    for split in ["TRAIN", "VAL", "TEST"]:

        timing = combine_split(
            dataset,
            split
        )

        timings.append(timing)

    # ------------------------------------------
    # Combine feature dictionaries
    # ------------------------------------------

    feature_ranges = (
        combine_feature_dictionaries()
    )

    save_json(
        OUTPUT_DIR / "extraction_timing.json",
        timings
    )

    # ------------------------------------------
    # Record final configuration
    # ------------------------------------------

    method_configurations = {}

    for method_name, method in METHODS.items():

        method_configurations[method_name] = (
            load_json(
                method["folder"]
                / "configuration.json"
            )
        )

    config = {

        "feature_set": "ALL",

        "number_of_features": TOTAL_FEATURES,

        "combination_method":
            "Horizontal concatenation",

        "feature_order": list(METHODS.keys()),

        "feature_ranges": feature_ranges,

        "method_configurations":
            method_configurations,

        "standardization_applied": False,

        "feature_selection_applied": False,

        "test_classification_performed": False
    }

    save_json(marker, config)

    print("\n" + "=" * 60)

    print("ALL FEATURES COMBINATION COMPLETED")

    print("=" * 60)

    print("TRAIN:", (2944, TOTAL_FEATURES))

    print("VAL:", (736, TOTAL_FEATURES))

    print("TEST:", (3669, TOTAL_FEATURES))

    print("Total features:", TOTAL_FEATURES)

    print("Standardization: NOT APPLIED")

    print("Feature selection: NOT APPLIED")

    print("TEST classification: NOT PERFORMED")

    print("Results saved to:", OUTPUT_DIR)

    print("=" * 60)


if __name__ == "__main__":

    main()
