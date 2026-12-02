from pathlib import Path
from time import perf_counter

import json
import numpy as np
import pandas as pd

from src.feature_scaling import (
    fit_standardizer,
    transform_features
)

from src.nearest_neighbors import (
    predict_1nn,
    calculate_accuracy
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

FEATURE_DIR = (
    ROOT / "features" / "handcrafted_baseline"
)

RESULTS_DIR = (
    ROOT / "results" / "handcrafted_1nn_baseline"
)


# ==================================================
# 2. EVALUATE HANDCRAFTED FEATURES
# ==================================================

def evaluate_handcrafted(feature_dir, results_dir):

    results_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # ------------------------------------------
    # Load experiment configuration
    # ------------------------------------------

    with open(
        feature_dir / "configuration.json",
        encoding="utf-8"
    ) as file:

        config = json.load(file)

    # ------------------------------------------
    # Load original feature matrices
    # ------------------------------------------

    X_train = np.load(
        feature_dir / "X_train_all_handcrafted.npy"
    )

    X_val = np.load(
        feature_dir / "X_val_all_handcrafted.npy"
    )

    y_train = np.load(
        feature_dir / "y_train.npy"
    )

    y_val = np.load(
        feature_dir / "y_val.npy"
    )

    print("=" * 60)

    print("ALL HANDCRAFTED - 1NN CLASSIFICATION")

    print("=" * 60)

    print("Configuration:", config)

    print("TRAIN features:", X_train.shape)

    print("TRAIN labels:", y_train.shape)

    print("VAL features:", X_val.shape)

    print("VAL labels:", y_val.shape)

    print(
        "Number of classes:",
        len(np.unique(y_train))
    )

    # Verify dimensions
    assert len(X_train) == len(y_train)

    assert len(X_val) == len(y_val)

    assert X_train.shape[1] == X_val.shape[1]

    assert np.all(np.isfinite(X_train))

    assert np.all(np.isfinite(X_val))

    # Verify saved image and label order
    train_samples = pd.read_csv(
        feature_dir / "train_samples.csv"
    )

    val_samples = pd.read_csv(
        feature_dir / "val_samples.csv"
    )

    np.testing.assert_array_equal(
        train_samples["class_id"].to_numpy(),
        y_train
    )

    np.testing.assert_array_equal(
        val_samples["class_id"].to_numpy(),
        y_val
    )

    # ==================================================
    # 3. FEATURE STANDARDIZATION
    # ==================================================

    print("\nStandardizing features...")

    start = perf_counter()

    # Fit on TRAIN only
    mean, scale = fit_standardizer(
        X_train
    )

    # Transform TRAIN and VAL using the same parameters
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

    assert np.all(np.isfinite(X_train_scaled))

    assert np.all(np.isfinite(X_val_scaled))

    # Verify TRAIN means
    assert np.allclose(
        X_train_scaled.mean(axis=0),
        0.0,
        atol=1e-6
    )

    print(
        "Scaler mean shape:",
        mean.shape
    )

    print(
        "Scaler scale shape:",
        scale.shape
    )

    print(
        "Scaled TRAIN shape:",
        X_train_scaled.shape
    )

    print(
        "Scaled VAL shape:",
        X_val_scaled.shape
    )

    # Save TRAIN scaler parameters
    np.save(
        results_dir / "scaler_mean.npy",
        mean
    )

    np.save(
        results_dir / "scaler_scale.npy",
        scale
    )

    # ==================================================
    # 4. RUN 1-NN CLASSIFIER
    # ==================================================

    print("\nRunning 1-NN classifier...")

    start = perf_counter()

    y_pred = predict_1nn(
        X_train_scaled,
        y_train,
        X_val_scaled
    )

    prediction_time = (
        perf_counter() - start
    )

    # ==================================================
    # 5. VALIDATION ACCURACY
    # ==================================================

    accuracy = calculate_accuracy(
        y_val,
        y_pred
    )

    correct = int(
        np.sum(y_val == y_pred)
    )

    incorrect = int(
        np.sum(y_val != y_pred)
    )

    prediction_ms_per_image = (
        1000 * prediction_time / len(y_val)
    )

    print("\n--- VALIDATION RESULTS ---")

    print("Total images:", len(y_val))

    print("Correct predictions:", correct)

    print("Incorrect predictions:", incorrect)

    print(
        "Validation accuracy:",
        f"{accuracy * 100:.2f}%"
    )

    print(
        "Standardization time:",
        f"{scaling_time:.4f} seconds"
    )

    print(
        "Total prediction time:",
        f"{prediction_time:.4f} seconds"
    )

    print(
        "Prediction time per image:",
        f"{prediction_ms_per_image:.4f} ms"
    )

    # ==================================================
    # 6. SAVE INDIVIDUAL PREDICTIONS
    # ==================================================

    class_to_breed = (
        train_samples[
            ["class_id", "breed"]
        ]
        .drop_duplicates()
        .set_index("class_id")["breed"]
        .to_dict()
    )

    predictions_table = pd.DataFrame({

        "filename":
            val_samples["filename"],

        "actual_class_id":
            y_val,

        "actual_breed":
            val_samples["breed"],

        "predicted_class_id":
            y_pred,

        "predicted_breed": [
            class_to_breed[label]
            for label in y_pred
        ],

        "correct":
            y_val == y_pred
    })

    predictions_table.to_csv(
        results_dir / "val_predictions.csv",
        index=False
    )

    np.save(
        results_dir / "y_val_pred.npy",
        y_pred
    )

    # ==================================================
    # 7. LOAD EXTRACTION TIMING
    # ==================================================

    with open(
        feature_dir / "extraction_timing.json",
        encoding="utf-8"
    ) as file:

        extraction_timing = json.load(file)

    timing_by_split = {
        entry["split"]: entry
        for entry in extraction_timing
    }

    train_timing = timing_by_split["TRAIN"]

    val_timing = timing_by_split["VAL"]

    # ==================================================
    # 8. SAVE EXPERIMENT SUMMARY
    # ==================================================

    summary = {

        "feature_set": "all_handcrafted",

        "number_of_features":
            int(X_train.shape[1]),

        "classifier": "1-NN from scratch",

        "distance": "Euclidean",

        "standardization": "TRAIN statistics only",

        "preprocessing": config,

        "train_images": len(y_train),

        "val_images": len(y_val),

        "number_of_classes":
            int(len(np.unique(y_train))),

        "correct_predictions": correct,

        "incorrect_predictions": incorrect,

        "validation_accuracy": accuracy,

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

        "standardization_seconds":
            scaling_time,

        "prediction_total_seconds":
            prediction_time,

        "prediction_ms_per_image":
            prediction_ms_per_image,

        "train_feature_memory_bytes":
            X_train.nbytes,

        "val_feature_memory_bytes":
            X_val.nbytes
    }

    with open(
        results_dir / "classification_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    # ==================================================
    # 9. DISPLAY SAMPLE PREDICTIONS
    # ==================================================

    print("\n--- FIRST 10 PREDICTIONS ---")

    print(
        predictions_table[
            [
                "actual_breed",
                "predicted_breed",
                "correct"
            ]
        ].head(10).to_string(index=False)
    )

    print("\n" + "=" * 60)

    print("HANDCRAFTED 1NN CLASSIFICATION COMPLETED")

    print("Results saved to:", results_dir)

    print("=" * 60)

    return summary


# ==================================================
# 10. MAIN
# ==================================================

def main():

    evaluate_handcrafted(
        FEATURE_DIR,
        RESULTS_DIR
    )


if __name__ == "__main__":

    main()
