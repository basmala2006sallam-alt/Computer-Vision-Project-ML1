from pathlib import Path
from time import perf_counter
import json

import numpy as np
import pandas as pd

from src.nearest_neighbors import (
    predict_1nn,
    calculate_accuracy
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

FEATURE_DIR = (
    ROOT / "features" / "colour_baseline"
)

RESULTS_DIR = (
    ROOT / "results" / "colour_1nn_baseline"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==================================================
# 2. LOAD STANDARDIZED FEATURES
# ==================================================

X_train = np.load(
    FEATURE_DIR / "X_train_scaled.npy"
)

X_val = np.load(
    FEATURE_DIR / "X_val_scaled.npy"
)

y_train = np.load(
    FEATURE_DIR / "y_train.npy"
)

y_val = np.load(
    FEATURE_DIR / "y_val.npy"
)

print("=" * 55)

print("COLOUR FEATURES - 1NN CLASSIFICATION")

print("=" * 55)

print("TRAIN features:", X_train.shape)

print("TRAIN labels:", y_train.shape)

print("VAL features:", X_val.shape)

print("VAL labels:", y_val.shape)

print(
    "Number of classes:",
    len(np.unique(y_train))
)


# ==================================================
# 3. CLASSIFY VALIDATION IMAGES
# ==================================================

print("\nRunning 1-NN classifier...")

start = perf_counter()

y_pred = predict_1nn(
    X_train,
    y_train,
    X_val
)

prediction_time = perf_counter() - start


# ==================================================
# 4. CALCULATE ACCURACY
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

time_per_image = (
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
    "Total prediction time:",
    f"{prediction_time:.4f} seconds"
)

print(
    "Prediction time per image:",
    f"{time_per_image:.4f} ms"
)


# ==================================================
# 5. LOAD IMAGE INFORMATION
# ==================================================

samples = pd.read_csv(
    FEATURE_DIR / "val_samples.csv"
)

train_samples = pd.read_csv(
    FEATURE_DIR / "train_samples.csv"
)

# Verify label order
np.testing.assert_array_equal(
    samples["class_id"].to_numpy(),
    y_val
)

np.testing.assert_array_equal(
    train_samples["class_id"].to_numpy(),
    y_train
)

# Map class IDs to breed names
class_to_breed = (
    train_samples[
        ["class_id", "breed"]
    ]
    .drop_duplicates()
    .set_index("class_id")["breed"]
    .to_dict()
)


# ==================================================
# 6. SAVE INDIVIDUAL PREDICTIONS
# ==================================================

predictions_table = pd.DataFrame({

    "filename": samples["filename"],

    "actual_class_id": y_val,

    "actual_breed": samples["breed"],

    "predicted_class_id": y_pred,

    "predicted_breed": [
        class_to_breed[label]
        for label in y_pred
    ],

    "correct": y_val == y_pred
})

predictions_table.to_csv(
    RESULTS_DIR / "val_predictions.csv",
    index=False
)

np.save(
    RESULTS_DIR / "y_val_pred.npy",
    y_pred
)


# ==================================================
# 7. SAVE CLASSIFICATION SUMMARY
# ==================================================

summary = {

    "feature_family": "Colour",

    "number_of_features": int(X_train.shape[1]),

    "classifier": "1-NN from scratch",

    "distance": "Euclidean",

    "standardization": "TRAIN statistics only",

    "preprocessing": {

        "resolution": [128, 128],

        "filter": "none",

        "contrast": "none",

        "intensity_normalization": False

    },

    "train_images": len(y_train),

    "val_images": len(y_val),

    "correct_predictions": correct,

    "incorrect_predictions": incorrect,

    "validation_accuracy": accuracy,

    "validation_accuracy_percent": accuracy * 100,

    "prediction_total_seconds": prediction_time,

    "prediction_ms_per_image": time_per_image

}

with open(
    RESULTS_DIR / "classification_summary.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=4
    )


# ==================================================
# 8. DISPLAY SAMPLE PREDICTIONS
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

print("\n" + "=" * 55)

print("1NN CLASSIFICATION COMPLETED")

print("Results saved to:", RESULTS_DIR)

print("=" * 55)
