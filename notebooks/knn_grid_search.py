from pathlib import Path
from time import perf_counter

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.feature_scaling import (
    fit_standardizer,
    transform_features
)

from src.knn_classifier import (
    predict_knn,
    calculate_confusion_matrix,
    calculate_classification_metrics
)


# ==================================================
# 1. PATHS AND CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

FEATURES_DIR = ROOT / "features"

RESULTS_DIR = ROOT / "results" / "knn_grid_search"

K_VALUES = (3, 5, 9, 15)

DISTANCE_METRICS = (
    "euclidean",
    "cosine"
)

BATCH_SIZE = 32

FEATURE_SETS = {

    "colour": (
        "handcrafted_final",
        "_colour",
        88
    ),

    "lbp": (
        "handcrafted_final",
        "_lbp",
        170
    ),

    "glcm": (
        "handcrafted_final",
        "_glcm",
        40
    ),

    "hog": (
        "handcrafted_final",
        "_hog",
        1764
    ),

    "pooled_hog": (
        "handcrafted_final",
        "_pooled_hog",
        36
    ),

    "all_handcrafted": (
        "handcrafted_final",
        "_all_handcrafted",
        2098
    ),

    "backbone": (
        "backbone_final",
        "",
        768
    ),

    "bovw": (
        "bovw_final",
        "",
        int(np.load(FEATURES_DIR / "bovw_final" / "X_train.npy", mmap_mode="r").shape[1])
    ),

    "all": (
        "all_final",
        "",
        int(np.load(FEATURES_DIR / "all_final" / "X_train.npy", mmap_mode="r").shape[1])
    )
}

EXPECTED_IMAGES = {

    "train": 2944,

    "val": 736,

    "test": 3669
}


# ==================================================
# 2. LOAD FEATURE MATRICES
# ==================================================

def load_feature_split(feature_set, split):

    split = split.lower()

    folder_name, suffix, count = (
        FEATURE_SETS[feature_set]
    )

    folder = FEATURES_DIR / folder_name

    X = np.load(
        folder / f"X_{split}{suffix}.npy"
    )

    y = np.load(
        folder / f"y_{split}.npy"
    )

    samples = pd.read_csv(
        folder / f"{split}_samples.csv"
    )

    reference_folder = (
        FEATURES_DIR / "all_final"
    )

    reference_samples = pd.read_csv(
        reference_folder
        / f"{split}_samples.csv"
    )

    reference_labels = np.load(
        reference_folder
        / f"y_{split}.npy"
    )

    # Verify feature dimensions
    assert X.shape == (
        EXPECTED_IMAGES[split],
        count
    )

    assert y.shape == (
        EXPECTED_IMAGES[split],
    )

    assert np.all(np.isfinite(X))

    assert len(np.unique(y)) == 37

    # Verify dataset alignment
    np.testing.assert_array_equal(
        samples["filename"].to_numpy(),
        reference_samples["filename"].to_numpy()
    )

    np.testing.assert_array_equal(
        y,
        samples["class_id"].to_numpy()
    )

    np.testing.assert_array_equal(
        y,
        reference_labels
    )

    return X, y


# ==================================================
# 3. EVALUATE ONE CLASSIFIER CONFIGURATION
# ==================================================

def evaluate_setting(
    X_train,
    y_train,
    X_query,
    y_query,
    k,
    metric
):

    start = perf_counter()

    predictions = predict_knn(
        X_train,
        y_train,
        X_query,
        k=k,
        metric=metric,
        batch_size=BATCH_SIZE
    )

    prediction_time = (
        perf_counter() - start
    )

    scores = calculate_classification_metrics(
        y_query,
        predictions,
        labels=np.unique(y_train)
    )

    result = {

        "k": k,

        "metric": metric,

        "correct_predictions":
            scores["correct_predictions"],

        "accuracy_percent":
            scores["accuracy"] * 100,

        "macro_f1":
            scores["macro_f1"],

        "prediction_total_seconds":
            prediction_time,

        "prediction_ms_per_image":
            1000 * prediction_time / len(y_query)
    }

    return result, predictions


# ==================================================
# 4. SAVE PREDICTIONS AND CONFUSION MATRIX
# ==================================================

def save_validation_outputs(
    feature_set,
    classifier,
    y_val,
    predictions,
    labels
):

    folder = RESULTS_DIR / feature_set

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    np.save(
        folder / f"y_val_pred_{classifier}.npy",
        predictions
    )

    matrix = calculate_confusion_matrix(
        y_val,
        predictions,
        labels=labels
    )

    np.save(
        folder / f"val_confusion_{classifier}.npy",
        matrix
    )

    np.save(
        folder / "class_labels.npy",
        labels
    )


# ==================================================
# 5. GRID SEARCH FOR ONE FEATURE SET
# ==================================================

def evaluate_feature_set(feature_set):

    print("\n" + "=" * 65)

    print("FEATURE SET:", feature_set)

    print("=" * 65)

    # Load TRAIN and VAL only
    X_train, y_train = load_feature_split(
        feature_set,
        "train"
    )

    X_val, y_val = load_feature_split(
        feature_set,
        "val"
    )

    feature_count = X_train.shape[1]

    train_memory = int(X_train.nbytes)

    val_memory = int(X_val.nbytes)

    print("TRAIN:", X_train.shape)

    print("VAL:", X_val.shape)

    # ------------------------------------------
    # Feature standardization
    # ------------------------------------------

    start = perf_counter()

    mean, scale = fit_standardizer(
        X_train
    )

    X_train = transform_features(
        X_train,
        mean,
        scale
    )

    X_val = transform_features(
        X_val,
        mean,
        scale
    )

    scaling_time = (
        perf_counter() - start
    )

    assert np.all(np.isfinite(X_train))

    assert np.all(np.isfinite(X_val))

    classes = np.unique(y_train)

    folder = RESULTS_DIR / feature_set

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    np.save(
        folder / "scaler_mean.npy",
        mean
    )

    np.save(
        folder / "scaler_scale.npy",
        scale
    )

    # ------------------------------------------
    # 1-NN baseline
    # ------------------------------------------

    baseline, baseline_predictions = (
        evaluate_setting(
            X_train,
            y_train,
            X_val,
            y_val,
            k=1,
            metric="euclidean"
        )
    )

    print(
        "\n1-NN accuracy:",
        f"{baseline['accuracy_percent']:.2f}%"
    )

    print(
        "1-NN macro-F1:",
        f"{baseline['macro_f1']:.4f}"
    )

    save_validation_outputs(
        feature_set,
        "1nn",
        y_val,
        baseline_predictions,
        classes
    )

    # ------------------------------------------
    # K-NN grid search
    # ------------------------------------------

    grid_results = []

    best = None

    best_predictions = None

    for metric in DISTANCE_METRICS:

        for k in K_VALUES:

            result, predictions = (
                evaluate_setting(
                    X_train,
                    y_train,
                    X_val,
                    y_val,
                    k=k,
                    metric=metric
                )
            )

            record = {

                "feature_set": feature_set,

                "number_of_features":
                    feature_count,

                **result
            }

            grid_results.append(record)

            print(
                f"K={k:2d} | "
                f"{metric:9s} | "
                f"VAL accuracy="
                f"{result['accuracy_percent']:.2f}% | "
                f"Macro-F1="
                f"{result['macro_f1']:.4f} | "
                f"Time/image="
                f"{result['prediction_ms_per_image']:.4f} ms"
            )

            # Select highest validation accuracy.
            # Ties retain the first setting:
            # Euclidean before cosine,
            # smaller K before larger K.

            if (
                best is None
                or result["correct_predictions"]
                > best["correct_predictions"]
            ):

                best = record.copy()

                best_predictions = (
                    predictions.copy()
                )

    for record in grid_results:

        record["selected"] = (

            record["k"] == best["k"]

            and

            record["metric"] == best["metric"]
        )

    # ------------------------------------------
    # Save selected K-NN results
    # ------------------------------------------

    save_validation_outputs(
        feature_set,
        "knn",
        y_val,
        best_predictions,
        classes
    )

    summary = {

        "feature_set": feature_set,

        "number_of_features":
            feature_count,

        "val_1nn_accuracy_percent":
            baseline["accuracy_percent"],

        "val_1nn_macro_f1":
            baseline["macro_f1"],

        "best_k":
            best["k"],

        "best_metric":
            best["metric"],

        "val_knn_accuracy_percent":
            best["accuracy_percent"],

        "val_knn_macro_f1":
            best["macro_f1"],

        "standardization_seconds":
            scaling_time,

        "val_1nn_prediction_ms_per_image":
            baseline["prediction_ms_per_image"],

        "val_knn_prediction_ms_per_image":
            best["prediction_ms_per_image"],

        "train_feature_memory_bytes":
            train_memory,

        "val_feature_memory_bytes":
            val_memory
    }

    print("\n--- SELECTED SETTING ---")

    print("Best K:", best["k"])

    print("Best distance:", best["metric"])

    print(
        "Best VAL accuracy:",
        f"{best['accuracy_percent']:.2f}%"
    )

    print(
        "Best VAL macro-F1:",
        f"{best['macro_f1']:.4f}"
    )

    return grid_results, summary, best


# ==================================================
# 6. ACCURACY VS K FIGURE
# ==================================================

def save_grid_figure(grid_table):

    fig, axes = plt.subplots(
        3, 3,
        figsize=(15, 12),
        constrained_layout=True
    )

    for ax, feature_set in zip(
        axes.ravel(),
        FEATURE_SETS
    ):

        subset = grid_table[
            grid_table["feature_set"] == feature_set
        ]

        for metric in DISTANCE_METRICS:

            rows = subset[
                subset["metric"] == metric
            ].sort_values("k")

            ax.plot(
                rows["k"],
                rows["accuracy_percent"],
                marker="o",
                linewidth=2,
                label=metric.capitalize()
            )

        selected = subset[
            subset["selected"]
        ]

        ax.scatter(
            selected["k"],
            selected["accuracy_percent"],
            s=130,
            facecolors="none",
            edgecolors="black",
            linewidths=2,
            zorder=5,
            label="Selected"
        )

        ax.set_title(feature_set)

        ax.set_xlabel("K")

        ax.set_ylabel("VAL accuracy (%)")

        ax.set_xticks(K_VALUES)

        ax.set_ylim(0, 100)

        ax.grid(alpha=0.25)

        ax.legend(fontsize=8)

    fig.suptitle(
        "K-NN Validation Accuracy vs K",
        fontsize=16
    )

    path = (
        RESULTS_DIR
        / "knn_accuracy_vs_k.png"
    )

    fig.savefig(
        path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Figure saved to:", path)


# ==================================================
# 7. FEATURE SET COMPARISON FIGURE
# ==================================================

def save_comparison_figure(table):

    fig, ax = plt.subplots(
        figsize=(13, 6),
        constrained_layout=True
    )

    positions = np.arange(len(table))

    width = 0.38

    bars_1nn = ax.bar(
        positions - width / 2,
        table["val_1nn_accuracy_percent"],
        width,
        label="1-NN"
    )

    bars_knn = ax.bar(
        positions + width / 2,
        table["val_knn_accuracy_percent"],
        width,
        label="Tuned K-NN"
    )

    ax.bar_label(
        bars_1nn,
        fmt="%.1f%%",
        fontsize=8,
        padding=3
    )

    ax.bar_label(
        bars_knn,
        fmt="%.1f%%",
        fontsize=8,
        padding=3
    )

    ax.set_xticks(positions)

    ax.set_xticklabels(
        table["feature_set"],
        rotation=30,
        ha="right"
    )

    ax.set_ylabel("VAL accuracy (%)")

    ax.set_title(
        "Feature Set Comparison - Validation"
    )

    ax.set_ylim(0, 105)

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.2
    )

    path = (
        RESULTS_DIR
        / "feature_set_accuracy_comparison.png"
    )

    fig.savefig(
        path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Figure saved to:", path)


# ==================================================
# 8. MAIN
# ==================================================

def main(reuse_unchanged=False):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 65)

    print("K-NN GRID SEARCH - ALL FEATURE SETS")

    print("=" * 65)

    print("Feature sets:", len(FEATURE_SETS))

    print("K values:", K_VALUES)

    print("Distance metrics:", DISTANCE_METRICS)

    print("Dataset: TRAIN and VAL only")

    all_grid_results = []

    feature_summaries = []

    best_settings = {}

    if reuse_unchanged:
        old_grid = pd.read_csv(RESULTS_DIR / "table_1_3_knn_grid_val.csv")
        old_summary = pd.read_csv(RESULTS_DIR / "table_1_2_feature_sets_val.csv")
        assert len(old_grid) == 72 and len(old_summary) == 9

    for feature_set in FEATURE_SETS:

        if reuse_unchanged and feature_set not in ("bovw", "all"):
            rows = old_grid[old_grid["feature_set"] == feature_set]
            assert len(rows) == 8
            grid = rows.to_dict("records")
            summary = old_summary.loc[old_summary["feature_set"] == feature_set].iloc[0].to_dict()
            best = rows.loc[rows["selected"]].iloc[0].to_dict()
            print("Reusing unchanged VAL results:", feature_set)
        else:
            grid, summary, best = evaluate_feature_set(feature_set)

        all_grid_results.extend(grid)

        feature_summaries.append(summary)

        best_settings[feature_set] = {

            "k": int(best["k"]),

            "metric": best["metric"],

            "number_of_features":
                int(best["number_of_features"]),

            "val_accuracy_percent":
                float(best["accuracy_percent"]),

            "val_macro_f1":
                float(best["macro_f1"])
        }

        # Save progress after each feature set
        pd.DataFrame(
            all_grid_results
        ).to_csv(
            RESULTS_DIR
            / "table_1_3_knn_grid_val.csv",
            index=False
        )

        pd.DataFrame(
            feature_summaries
        ).to_csv(
            RESULTS_DIR
            / "table_1_2_feature_sets_val.csv",
            index=False
        )

        with open(
            RESULTS_DIR / "best_knn_settings.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                best_settings,
                file,
                indent=4
            )

    # ------------------------------------------
    # Final verification
    # ------------------------------------------

    grid_table = pd.DataFrame(
        all_grid_results
    )

    comparison = pd.DataFrame(
        feature_summaries
    )

    assert len(grid_table) == 72

    assert len(comparison) == 9

    assert len(best_settings) == 9

    assert grid_table["selected"].sum() == 9

    # ------------------------------------------
    # Save figures
    # ------------------------------------------

    save_grid_figure(grid_table)

    save_comparison_figure(comparison)

    # ------------------------------------------
    # Final results
    # ------------------------------------------

    print("\n" + "=" * 65)

    print("FINAL VALIDATION COMPARISON")

    print("=" * 65)

    display_columns = [

        "feature_set",

        "number_of_features",

        "val_1nn_accuracy_percent",

        "best_k",

        "best_metric",

        "val_knn_accuracy_percent",

        "val_knn_macro_f1"
    ]

    print(
        comparison[
            display_columns
        ].round(4).to_string(index=False)
    )

    best_overall = comparison.loc[
        comparison[
            "val_knn_accuracy_percent"
        ].idxmax()
    ]

    print("\n--- BEST OVERALL VALIDATION RESULT ---")

    print(
        "Feature set:",
        best_overall["feature_set"]
    )

    print("K:", best_overall["best_k"])

    print(
        "Distance:",
        best_overall["best_metric"]
    )

    print(
        "VAL accuracy:",
        f"{best_overall['val_knn_accuracy_percent']:.2f}%"
    )

    print("\n" + "=" * 65)

    print("K-NN GRID SEARCH COMPLETED")

    print("Feature sets evaluated:", len(comparison))

    print("1-NN experiments:", len(comparison))

    print("K-NN experiments:", len(grid_table))

    print("Selected K-NN settings:", len(best_settings))

    print("TEST classification: NOT PERFORMED")

    print("Results saved to:", RESULTS_DIR)

    print("=" * 65)


if __name__ == "__main__":

    main()
