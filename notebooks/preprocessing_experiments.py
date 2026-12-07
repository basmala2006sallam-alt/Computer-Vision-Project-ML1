from pathlib import Path
from dataclasses import asdict, replace
from time import perf_counter

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.handcrafted_pipeline import (
    PreprocessingConfig,
    get_handcrafted_feature_names
)

from src.extract_handcrafted_dataset import (
    extract_split,
    save_feature_dictionary
)

from src.feature_scaling import (
    fit_standardizer,
    transform_features
)

from src.nearest_neighbors import (
    calculate_accuracy
)

from notebooks.handcrafted_diagnostics import (
    predict_1nn_fast
)


# ==================================================
# 1. PATHS AND CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

SPLIT_DIR = ROOT / "splits"

BASELINE_DIR = (
    ROOT / "features" / "handcrafted_baseline"
)

FEATURES_DIR = (
    ROOT / "features" / "preprocessing_experiments"
)

RESULTS_DIR = (
    ROOT / "results" / "preprocessing_experiments"
)

FEATURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

BASELINE = PreprocessingConfig()

FEATURE_SETS = (
    "colour",
    "lbp",
    "glcm",
    "hog",
    "pooled_hog",
    "all_handcrafted"
)


# ==================================================
# 2. UNIQUE EXPERIMENT NAME
# ==================================================

def configuration_name(config):

    return (
        f"size{config.size}"
        f"_filter_{config.filter_type}"
        f"_contrast_{config.contrast_type}"
        f"_norm{int(config.normalize)}"
    )


# ==================================================
# 3. CHECK SAVED FEATURES
# ==================================================

def cache_is_complete(folder, config):

    required_files = [
        "configuration.json",
        "feature_dictionary.json",
        "extraction_timing.json"
    ]

    for split in ["train", "val"]:

        required_files.extend([
            f"y_{split}.npy",
            f"{split}_samples.csv"
        ])

        for feature_set in FEATURE_SETS:

            required_files.append(
                f"X_{split}_{feature_set}.npy"
            )

    if not all(
        (folder / name).is_file()
        for name in required_files
    ):

        return False

    with open(
        folder / "configuration.json",
        encoding="utf-8"
    ) as file:

        saved_config = json.load(file)

    return saved_config == asdict(config)


# ==================================================
# 4. EXTRACT OR REUSE FEATURES
# ==================================================

def prepare_features(dataset, config):

    if config == BASELINE:

        if not cache_is_complete(
            BASELINE_DIR, config
        ):

            raise ValueError(
                "Baseline features are missing "
                "or configuration is incorrect"
            )

        print("Reusing existing baseline features.")

        return BASELINE_DIR

    experiment_name = configuration_name(
        config
    )

    folder = FEATURES_DIR / experiment_name

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    # Reuse completed extraction
    if cache_is_complete(folder, config):

        print("Reusing saved features.")

        return folder

    # Remove completion marker before extraction
    marker = folder / "configuration.json"

    if marker.exists():

        marker.unlink()

    # Extract TRAIN features
    train_timing = extract_split(
        dataset,
        "TRAIN",
        config,
        folder
    )

    # Extract VAL features
    val_timing = extract_split(
        dataset,
        "VAL",
        config,
        folder
    )

    # Save feature dictionary
    save_feature_dictionary(
        config,
        folder
    )

    # Save computational cost
    with open(
        folder / "extraction_timing.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            [train_timing, val_timing],
            file,
            indent=4
        )

    # Save configuration last
    # Indicates completed extraction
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

    return folder


# ==================================================
# 5. EVALUATE ONE CONFIGURATION
# ==================================================

def evaluate_configuration(dataset, config):

    name = configuration_name(config)

    print("\n" + "=" * 70)

    print("EXPERIMENT:", name)

    print("Configuration:", config)

    print("=" * 70)

    # Extract or load existing features
    folder = prepare_features(
        dataset,
        config
    )

    X_train = np.load(
        folder / "X_train_all_handcrafted.npy"
    )

    X_val = np.load(
        folder / "X_val_all_handcrafted.npy"
    )

    y_train = np.load(
        folder / "y_train.npy"
    )

    y_val = np.load(
        folder / "y_val.npy"
    )

    # ------------------------------------------
    # Verify feature dimensions and split order
    # ------------------------------------------

    expected_features = len(
        get_handcrafted_feature_names(
            config.size
        )["all_handcrafted"]
    )

    for split, X, y in [
        ("train", X_train, y_train),
        ("val", X_val, y_val)
    ]:

        indices = np.load(
            SPLIT_DIR / f"{split}_indices.npy"
        )

        expected_samples = dataset.iloc[
            indices
        ]

        saved_samples = pd.read_csv(
            folder / f"{split}_samples.csv"
        )

        np.testing.assert_array_equal(
            expected_samples["filename"].to_numpy(),
            saved_samples["filename"].to_numpy()
        )

        np.testing.assert_array_equal(
            expected_samples["class_id"].to_numpy(),
            y
        )

        assert X.shape == (
            len(indices),
            expected_features
        )

        assert np.all(np.isfinite(X))

    # ------------------------------------------
    # Standardization: fit TRAIN only
    # ------------------------------------------

    start = perf_counter()

    mean, scale = fit_standardizer(
        X_train
    )

    X_train_scaled = transform_features(
        X_train,
        mean,
        scale
    )

    X_val_scaled = transform_features(
        X_val,
        mean,
        scale
    )

    scaling_time = perf_counter() - start

    # ------------------------------------------
    # Optimized 1-NN classifier
    # ------------------------------------------

    start = perf_counter()

    y_pred, _ = predict_1nn_fast(
        X_train_scaled,
        y_train,
        X_val_scaled
    )

    prediction_time = (
        perf_counter() - start
    )

    # Verify original baseline predictions
    if config == BASELINE:

        original_predictions = np.load(
            ROOT / "results"
            / "handcrafted_1nn_baseline"
            / "y_val_pred.npy"
        )

        np.testing.assert_array_equal(
            original_predictions,
            y_pred
        )

    # ------------------------------------------
    # Accuracy
    # ------------------------------------------

    accuracy = calculate_accuracy(
        y_val,
        y_pred
    )

    correct = int(
        np.sum(y_pred == y_val)
    )

    # ------------------------------------------
    # Load extraction timing
    # ------------------------------------------

    with open(
        folder / "extraction_timing.json",
        encoding="utf-8"
    ) as file:

        timing = json.load(file)

    timing_by_split = {
        entry["split"]: entry
        for entry in timing
    }

    train_timing = timing_by_split["TRAIN"]

    val_timing = timing_by_split["VAL"]

    total_images = (
        len(y_train) + len(y_val)
    )

    mean_preprocessing_time = (
        1000 * sum(
            entry["preprocessing_total_seconds"]
            for entry in timing
        ) / total_images
    )

    mean_extraction_time = (
        1000 * sum(
            entry["extraction_total_seconds"]
            for entry in timing
        ) / total_images
    )

    # ------------------------------------------
    # Save experiment results
    # ------------------------------------------

    result_folder = RESULTS_DIR / name

    result_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    np.save(
        result_folder / "y_val_pred.npy",
        y_pred
    )

    summary = {

        "experiment": name,

        **asdict(config),

        "number_of_features":
            expected_features,

        "correct_predictions":
            correct,

        "incorrect_predictions":
            int(len(y_val) - correct),

        "validation_accuracy_percent":
            accuracy * 100,

        "train_preprocessing_ms_per_image":
            train_timing["preprocessing_ms_per_image"],

        "val_preprocessing_ms_per_image":
            val_timing["preprocessing_ms_per_image"],

        "train_extraction_ms_per_image":
            train_timing["extraction_ms_per_image"],

        "val_extraction_ms_per_image":
            val_timing["extraction_ms_per_image"],

        "mean_preprocessing_ms_per_image":
            mean_preprocessing_time,

        "mean_extraction_ms_per_image":
            mean_extraction_time,

        "total_feature_processing_ms_per_image":
            mean_preprocessing_time
            + mean_extraction_time,

        "standardization_seconds":
            scaling_time,

        "prediction_total_seconds":
            prediction_time,

        "prediction_ms_per_image":
            1000 * prediction_time / len(y_val),

        "train_feature_memory_bytes":
            int(X_train.nbytes),

        "val_feature_memory_bytes":
            int(X_val.nbytes)
    }

    with open(
        result_folder / "summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\n--- EXPERIMENT RESULTS ---")

    print("Features:", expected_features)

    print("Correct predictions:", correct)

    print(
        "VAL accuracy:",
        f"{accuracy * 100:.2f}%"
    )

    print(
        "Preprocessing time per image:",
        f"{mean_preprocessing_time:.4f} ms"
    )

    print(
        "Extraction time per image:",
        f"{mean_extraction_time:.4f} ms"
    )

    print(
        "Prediction time per image:",
        f"{summary['prediction_ms_per_image']:.4f} ms"
    )

    return summary


# ==================================================
# 6. COMPARE ONE PREPROCESSING STAGE
# ==================================================

def run_stage(
    stage_name,
    candidates,
    dataset,
    evaluated,
    stage_records
):

    print("\n" + "#" * 70)

    print("STAGE:", stage_name)

    print("#" * 70)

    candidate_results = []

    for config in candidates:

        name = configuration_name(config)

        # Avoid evaluating the same configuration twice
        if name not in evaluated:

            evaluated[name] = (
                evaluate_configuration(
                    dataset,
                    config
                )
            )

            # Save unique experiments after each run
            pd.DataFrame(
                list(evaluated.values())
            ).to_csv(
                RESULTS_DIR
                / "table_1_1_unique_experiments.csv",
                index=False
            )

        result = evaluated[name]

        candidate_results.append(
            (config, result)
        )

    # Choose highest VAL accuracy
    # If tied, retain the first candidate
    best_config, best_result = max(
        candidate_results,
        key=lambda item:
            item[1]["correct_predictions"]
    )

    # Record every candidate in this stage
    for config, result in candidate_results:

        stage_records.append({

            "stage": stage_name,

            **result,

            "selected":
                config == best_config
        })

    table = pd.DataFrame([
        {

            "size": result["size"],

            "filter": result["filter_type"],

            "contrast": result["contrast_type"],

            "normalize": result["normalize"],

            "features":
                result["number_of_features"],

            "VAL_accuracy_percent":
                result["validation_accuracy_percent"]

        }

        for _, result in candidate_results
    ])

    print("\n--- STAGE COMPARISON ---")

    print(
        table.round(4).to_string(
            index=False
        )
    )

    print("\nSelected configuration:")

    print(best_config)

    print(
        "Selected VAL accuracy:",
        f"{best_result['validation_accuracy_percent']:.2f}%"
    )

    pd.DataFrame(stage_records).to_csv(
        RESULTS_DIR / "table_1_1_preprocessing.csv",
        index=False
    )

    return best_config


# ==================================================
# 7. VISUALIZE PREPROCESSING RESULTS
# ==================================================

def save_results_figure(stage_records):

    table = pd.DataFrame(stage_records)

    stages = [
        "Resolution",
        "Filtering",
        "Contrast",
        "Normalization"
    ]

    fig, axes = plt.subplots(
        2, 2,
        figsize=(13, 9),
        constrained_layout=True
    )

    ymax = max(
        5.0,
        table["validation_accuracy_percent"].max()
        * 1.25
    )

    for ax, stage in zip(
        axes.ravel(), stages
    ):

        subset = table[
            table["stage"] == stage
        ]

        if stage == "Resolution":

            labels = [
                f"{size}x{size}"
                for size in subset["size"]
            ]

        elif stage == "Filtering":

            labels = subset["filter_type"]

        elif stage == "Contrast":

            labels = subset["contrast_type"]

        else:

            labels = [
                "On" if value else "Off"
                for value in subset["normalize"]
            ]

        values = subset[
            "validation_accuracy_percent"
        ]

        colors = [

            "seagreen" if selected
            else "steelblue"

            for selected in subset["selected"]
        ]

        bars = ax.bar(
            labels,
            values,
            color=colors
        )

        ax.bar_label(
            bars,
            labels=[
                f"{value:.2f}%"
                for value in values
            ],
            padding=3
        )

        ax.set_title(stage)

        ax.set_ylabel("VAL accuracy (%)")

        ax.set_ylim(0, ymax)

        ax.grid(
            axis="y",
            alpha=0.2
        )

    fig.suptitle(
        "Preprocessing Experiments - "
        "All Handcrafted Features + 1-NN",
        fontsize=15
    )

    path = (
        RESULTS_DIR
        / "preprocessing_accuracy_comparison.png"
    )

    fig.savefig(
        path,
        dpi=200,
        bbox_inches="tight"
    )

    print("Figure saved to:", path)

    plt.close(fig)


# ==================================================
# 8. MAIN EXPERIMENT PIPELINE
# ==================================================

def main():

    dataset = pd.read_csv(
        SPLIT_DIR / "dataset_manifest.csv"
    )

    evaluated = {}

    stage_records = []

    # ------------------------------------------
    # STAGE 1: RESOLUTION
    # ------------------------------------------

    resolution_candidates = [

        replace(BASELINE, size=size)

        for size in (128, 96, 64)
    ]

    best = run_stage(
        "Resolution",
        resolution_candidates,
        dataset,
        evaluated,
        stage_records
    )

    # ------------------------------------------
    # STAGE 2: FILTERING
    # ------------------------------------------

    filter_candidates = [

        replace(best, filter_type=filter_type)

        for filter_type in (
            "none",
            "mean",
            "gaussian",
            "median"
        )
    ]

    best = run_stage(
        "Filtering",
        filter_candidates,
        dataset,
        evaluated,
        stage_records
    )

    # ------------------------------------------
    # STAGE 3: CONTRAST
    # ------------------------------------------

    contrast_candidates = [

        replace(best, contrast_type=contrast_type)

        for contrast_type in (
            "none",
            "stretch",
            "equalization"
        )
    ]

    best = run_stage(
        "Contrast",
        contrast_candidates,
        dataset,
        evaluated,
        stage_records
    )

    # ------------------------------------------
    # STAGE 4: NORMALIZATION
    # ------------------------------------------

    normalization_candidates = [

        replace(best, normalize=False),

        replace(best, normalize=True)
    ]

    best = run_stage(
        "Normalization",
        normalization_candidates,
        dataset,
        evaluated,
        stage_records
    )

    # ------------------------------------------
    # SAVE FINAL CONFIGURATION
    # ------------------------------------------

    best_name = configuration_name(best)

    best_result = evaluated[best_name]

    final_configuration = {

        "configuration": asdict(best),

        "selection_metric":
            "VAL accuracy",

        "selection_method":
            "Sequential preprocessing selection",

        "descriptor":
            "all_handcrafted",

        "classifier":
            "1-NN Euclidean",

        "number_of_features":
            best_result["number_of_features"],

        "validation_accuracy_percent":
            best_result["validation_accuracy_percent"],

        "feature_directory": (
            BASELINE_DIR
            if best == BASELINE
            else FEATURES_DIR / best_name
        ).relative_to(ROOT).as_posix()
    }

    with open(
        RESULTS_DIR / "best_preprocessing.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            final_configuration,
            file,
            indent=4
        )

    # Save comparison figure
    save_results_figure(
        stage_records
    )

    print("\n" + "=" * 70)

    print("PREPROCESSING EXPERIMENTS COMPLETED")

    print("=" * 70)

    print(
        "Unique experiments:",
        len(evaluated)
    )

    print(
        "Final configuration:",
        best
    )

    print(
        "Final feature count:",
        best_result["number_of_features"]
    )

    print(
        "Best VAL accuracy:",
        f"{best_result['validation_accuracy_percent']:.2f}%"
    )

    print(
        "Results saved to:",
        RESULTS_DIR
    )


if __name__ == "__main__":

    main()
