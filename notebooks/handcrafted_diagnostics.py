from pathlib import Path
from time import perf_counter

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
    ROOT / "results" / "handcrafted_diagnostics"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

FEATURE_SETS = [
    "colour",
    "lbp",
    "glcm",
    "hog",
    "pooled_hog",
    "all_handcrafted"
]


# ==================================================
# 2. FASTER VECTORIZED 1-NN
# ==================================================

def predict_1nn_fast(
    X_train,
    y_train,
    X_query,
    batch_size=32
):

    X_train = np.asarray(
        X_train, dtype=np.float64
    )

    X_query = np.asarray(
        X_query, dtype=np.float64
    )

    y_train = np.asarray(y_train)

    if X_train.ndim != 2 or X_query.ndim != 2:
        raise ValueError("Expected 2D matrices")

    if X_train.shape[1] != X_query.shape[1]:
        raise ValueError("Feature count mismatch")

    if y_train.shape != (len(X_train),):
        raise ValueError("Label count mismatch")

    if not np.all(np.isfinite(X_train)):
        raise ValueError("Invalid TRAIN features")

    if not np.all(np.isfinite(X_query)):
        raise ValueError("Invalid query features")

    # Squared norms of TRAIN vectors
    train_norms = np.sum(
        X_train ** 2,
        axis=1
    )

    nearest_indices = np.empty(
        len(X_query),
        dtype=np.int64
    )

    # Process query images in small batches
    for start in range(
        0, len(X_query), batch_size
    ):

        end = min(
            start + batch_size,
            len(X_query)
        )

        batch = X_query[start:end]

        query_norms = np.sum(
            batch ** 2,
            axis=1
        )

        # Squared Euclidean distance
        distances_squared = (
            query_norms[:, None]
            + train_norms[None, :]
            - 2.0 * (batch @ X_train.T)
        )

        # Remove negative floating-point roundoff
        np.maximum(
            distances_squared,
            0.0,
            out=distances_squared
        )

        nearest_indices[start:end] = (
            np.argmin(
                distances_squared,
                axis=1
            )
        )

    predictions = y_train[nearest_indices]

    return predictions, nearest_indices


# ==================================================
# 3. VERIFY OPTIMIZED CLASSIFIER
# ==================================================

def verify_classifier():

    rng = np.random.default_rng(42)

    X_train = rng.normal(size=(50, 20))

    X_query = rng.normal(size=(15, 20))

    y_train = np.arange(50)

    original_predictions = predict_1nn(
        X_train,
        y_train,
        X_query
    )

    fast_predictions, _ = predict_1nn_fast(
        X_train,
        y_train,
        X_query
    )

    np.testing.assert_array_equal(
        original_predictions,
        fast_predictions
    )

    print("Classifier equivalence test: PASSED")


# ==================================================
# 4. VERIFY COLOUR BASELINE CONSISTENCY
# ==================================================

def verify_colour_features():

    old_dir = (
        ROOT / "features" / "colour_baseline"
    )

    for split in ["train", "val"]:

        old_features = np.load(
            old_dir / f"X_{split}.npy"
        )

        new_features = np.load(
            FEATURE_DIR / f"X_{split}_colour.npy"
        )

        np.testing.assert_array_equal(
            old_features,
            new_features
        )

        old_labels = np.load(
            old_dir / f"y_{split}.npy"
        )

        new_labels = np.load(
            FEATURE_DIR / f"y_{split}.npy"
        )

        np.testing.assert_array_equal(
            old_labels,
            new_labels
        )

        old_samples = pd.read_csv(
            old_dir / f"{split}_samples.csv"
        )

        new_samples = pd.read_csv(
            FEATURE_DIR / f"{split}_samples.csv"
        )

        np.testing.assert_array_equal(
            old_samples["filename"].to_numpy(),
            new_samples["filename"].to_numpy()
        )

    print("Colour feature consistency: PASSED")

    print("Dataset order consistency: PASSED")


# ==================================================
# 5. MEASURE DISTANCE CONTRIBUTIONS
# ==================================================

def analyze_distance_contributions(
    X_train,
    X_val,
    nearest_indices,
    feature_counts
):

    differences = (
        X_val - X_train[nearest_indices]
    )

    contributions = []

    offset = 0

    for name, count in feature_counts.items():

        end = offset + count

        contribution = np.sum(
            differences[:, offset:end] ** 2
        )

        contributions.append({

            "feature_set": name,

            "number_of_features": count,

            "squared_distance_sum":
                float(contribution)
        })

        offset = end

    assert offset == X_train.shape[1]

    total = sum(
        row["squared_distance_sum"]
        for row in contributions
    )

    for row in contributions:

        row["distance_contribution_percent"] = (
            100.0 * row["squared_distance_sum"] / total
            if total > 0 else 0.0
        )

    table = pd.DataFrame(contributions)

    table.to_csv(
        RESULTS_DIR / "distance_contributions.csv",
        index=False
    )

    print("\n--- DISTANCE CONTRIBUTIONS ---")

    print(
        table[
            [
                "feature_set",
                "number_of_features",
                "distance_contribution_percent"
            ]
        ].round(4).to_string(index=False)
    )


# ==================================================
# 6. MAIN DIAGNOSTIC EXPERIMENT
# ==================================================

def main():

    print("=" * 60)
    print("HANDCRAFTED FEATURE DIAGNOSTICS")
    print("=" * 60)

    verify_classifier()

    verify_colour_features()

    y_train = np.load(
        FEATURE_DIR / "y_train.npy"
    )

    y_val = np.load(
        FEATURE_DIR / "y_val.npy"
    )

    records = []

    feature_counts = {}

    for feature_set in FEATURE_SETS:

        print("\n" + "=" * 60)

        print("Feature set:", feature_set)

        # Load original features
        X_train = np.load(
            FEATURE_DIR
            / f"X_train_{feature_set}.npy"
        )

        X_val = np.load(
            FEATURE_DIR
            / f"X_val_{feature_set}.npy"
        )

        assert len(X_train) == len(y_train)

        assert len(X_val) == len(y_val)

        number_of_features = X_train.shape[1]

        if feature_set != "all_handcrafted":

            feature_counts[feature_set] = (
                number_of_features
            )

        # Standardization: TRAIN only
        mean, scale = fit_standardizer(
            X_train
        )

        X_train = transform_features(
            X_train, mean, scale
        )

        X_val = transform_features(
            X_val, mean, scale
        )

        # Classification
        start = perf_counter()

        y_pred, nearest_indices = predict_1nn_fast(
            X_train,
            y_train,
            X_val
        )

        prediction_time = (
            perf_counter() - start
        )

        # Calculate accuracy
        accuracy = calculate_accuracy(
            y_val,
            y_pred
        )

        correct = int(
            np.sum(y_pred == y_val)
        )

        print("Number of features:", number_of_features)

        print("Correct predictions:", correct)

        print(
            "VAL accuracy:",
            f"{100 * accuracy:.2f}%"
        )

        print(
            "Prediction time:",
            f"{prediction_time:.4f} s"
        )

        # Compare against previously saved predictions
        if feature_set in (
            "colour", "all_handcrafted"
        ):

            folder = (
                "colour_1nn_baseline"
                if feature_set == "colour"
                else "handcrafted_1nn_baseline"
            )

            old_predictions = np.load(
                ROOT / "results" / folder
                / "y_val_pred.npy"
            )

            differences = int(
                np.sum(
                    old_predictions != y_pred
                )
            )

            print(
                "Prediction differences vs original:",
                differences
            )

            if differences != 0:

                raise ValueError(
                    "Optimized classifier predictions differ. "
                    "Check numerical precision before continuing."
                )

        records.append({

            "feature_set": feature_set,

            "number_of_features":
                number_of_features,

            "correct_predictions":
                correct,

            "validation_accuracy_percent":
                accuracy * 100,

            "prediction_total_seconds":
                prediction_time,

            "prediction_ms_per_image":
                1000 * prediction_time / len(y_val)
        })

        np.save(
            RESULTS_DIR
            / f"y_val_pred_{feature_set}.npy",
            y_pred
        )

        if feature_set == "all_handcrafted":

            analyze_distance_contributions(
                X_train,
                X_val,
                nearest_indices,
                feature_counts
            )

    # Save diagnostic results
    table = pd.DataFrame(records)

    table.to_csv(
        RESULTS_DIR / "baseline_comparison.csv",
        index=False
    )

    print("\n" + "=" * 60)

    print("FINAL BASELINE COMPARISON")

    print("=" * 60)

    print(
        table.round(4).to_string(index=False)
    )

    print("\nDIAGNOSTICS COMPLETED")

    print("Results saved to:", RESULTS_DIR)


if __name__ == "__main__":

    main()
