from pathlib import Path
from time import perf_counter
from importlib.metadata import version

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from mrmr import mrmr_classif

from src.feature_scaling import (
    fit_standardizer,
    transform_features
)

from notebooks.knn_grid_search import (
    load_feature_split,
    evaluate_setting
)


# ==================================================
# 1. PATHS AND CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

FEATURE_DIR = ROOT / "features" / "all_final"

GRID_DIR = ROOT / "results" / "knn_grid_search"

RESULTS_DIR = ROOT / "results" / "mrmr_experiments"

FEATURE_COUNTS = (20, 50, 100)

METHODS = (
    "handcrafted",
    "backbone",
    "bovw"
)

N_JOBS = 1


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
# 3. LOAD FEATURE DICTIONARY
# ==================================================

def load_feature_dictionary():

    dictionary = load_json(
        FEATURE_DIR / "feature_dictionary.json"
    )

    assert len(dictionary) == np.load(FEATURE_DIR / "X_train.npy", mmap_mode="r").shape[1]

    assert [
        entry["index"]
        for entry in dictionary
    ] == list(range(len(dictionary)))

    names = [
        entry["name"]
        for entry in dictionary
    ]

    assert len(names) == len(set(names))

    return dictionary, names


# ==================================================
# 4. SELECT FEATURES USING TRAIN ONLY
# ==================================================

def select_features(
    X_train,
    y_train,
    feature_names,
    feature_count
):

    # Use original feature values
    X_df = pd.DataFrame(
        X_train.astype(np.float64),
        columns=feature_names
    )

    y_series = pd.Series(
        y_train,
        index=X_df.index
    )

    start = perf_counter()

    selected_names = mrmr_classif(

        X=X_df,

        y=y_series,

        K=feature_count,

        relevance="f",

        redundancy="c",

        denominator="mean",

        only_same_domain=False,

        return_scores=False,

        n_jobs=N_JOBS,

        show_progress=True
    )

    selection_time = (
        perf_counter() - start
    )

    assert len(selected_names) == feature_count

    assert len(set(selected_names)) == feature_count

    name_to_index = {

        name: index

        for index, name in enumerate(feature_names)
    }

    selected_indices = np.array([

        name_to_index[name]

        for name in selected_names

    ], dtype=np.int64)

    return selected_indices, selection_time


# ==================================================
# 5. IDENTIFY SELECTED FEATURES
# ==================================================

def describe_selected_features(
    dictionary,
    selected_indices
):

    rows = []

    for rank, index in enumerate(
        selected_indices,
        start=1
    ):

        entry = dictionary[int(index)]

        rows.append({

            "selection_rank": rank,

            "original_index": int(index),

            "name": entry["name"],

            "source_method": entry["source_method"],

            "feature_set": entry["feature_set"],

            "computation": entry["computation"]
        })

    table = pd.DataFrame(rows)

    method_counts = {

        method: int(
            (table["source_method"] == method).sum()
        )

        for method in METHODS
    }

    assert sum(
        method_counts.values()
    ) == len(selected_indices)

    return table, method_counts


# ==================================================
# 6. RUN ONE MRMR EXPERIMENT
# ==================================================

def evaluate_mrmr(
    X_train,
    y_train,
    X_val,
    y_val,
    dictionary,
    feature_names,
    feature_count,
    classifier_k,
    metric
):

    print("\n" + "=" * 65)

    print(
        "mRMR selected feature count:",
        feature_count
    )

    print("=" * 65)

    folder = RESULTS_DIR / f"k_{feature_count}"

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    # ------------------------------------------
    # Feature selection: TRAIN only
    # ------------------------------------------

    selected_indices, selection_time = (
        select_features(
            X_train,
            y_train,
            feature_names,
            feature_count
        )
    )

    # ------------------------------------------
    # Select ORIGINAL feature values
    # ------------------------------------------

    X_train_selected = X_train[
        :, selected_indices
    ]

    X_val_selected = X_val[
        :, selected_indices
    ]

    assert X_train_selected.shape == (
        len(y_train),
        feature_count
    )

    assert X_val_selected.shape == (
        len(y_val),
        feature_count
    )

    assert np.all(np.isfinite(X_train_selected))

    assert np.all(np.isfinite(X_val_selected))

    # ------------------------------------------
    # Standardize using TRAIN only
    # ------------------------------------------

    start = perf_counter()

    mean, scale = fit_standardizer(
        X_train_selected
    )

    X_train_scaled = transform_features(
        X_train_selected,
        mean,
        scale
    )

    X_val_scaled = transform_features(
        X_val_selected,
        mean,
        scale
    )

    scaling_time = (
        perf_counter() - start
    )

    # ------------------------------------------
    # Fixed K-NN classifier
    # ------------------------------------------

    scores, predictions = evaluate_setting(
        X_train_scaled,
        y_train,
        X_val_scaled,
        y_val,
        k=classifier_k,
        metric=metric
    )

    # ------------------------------------------
    # Count selected features from each method
    # ------------------------------------------

    selected_table, method_counts = (
        describe_selected_features(
            dictionary,
            selected_indices
        )
    )

    # ------------------------------------------
    # Save selected feature indices and scalers
    # ------------------------------------------

    np.save(
        folder / "selected_indices.npy",
        selected_indices
    )

    np.save(
        folder / "scaler_mean.npy",
        mean
    )

    np.save(
        folder / "scaler_scale.npy",
        scale
    )

    np.save(
        folder / "y_val_pred.npy",
        predictions
    )

    selected_table.to_csv(
        folder / "selected_features.csv",
        index=False
    )

    # Save dictionary for this reduced feature set
    selected_dictionary = []

    for rank, index in enumerate(
        selected_indices
    ):

        entry = dictionary[int(index)].copy()

        entry["original_all_index"] = int(index)

        entry["index"] = rank

        selected_dictionary.append(entry)

    save_json(
        folder / "feature_dictionary.json",
        selected_dictionary
    )

    # ------------------------------------------
    # Calculate feature reduction
    # ------------------------------------------

    reduction = 100.0 * (
        1.0 - feature_count / X_train.shape[1]
    )

    result = {

        "selected_feature_count":
            feature_count,

        "original_feature_count":
            X_train.shape[1],

        "feature_reduction_percent":
            reduction,

        "classifier_k":
            classifier_k,

        "metric":
            metric,

        "val_accuracy_percent":
            scores["accuracy_percent"],

        "val_macro_f1":
            scores["macro_f1"],

        "correct_predictions":
            scores["correct_predictions"],

        "selection_seconds":
            selection_time,

        "standardization_seconds":
            scaling_time,

        "val_prediction_total_seconds":
            scores["prediction_total_seconds"],

        "val_prediction_ms_per_image":
            scores["prediction_ms_per_image"],

        "train_feature_memory_bytes":
            int(X_train_selected.nbytes),

        "val_feature_memory_bytes":
            int(X_val_selected.nbytes),

        "handcrafted_features":
            method_counts["handcrafted"],

        "backbone_features":
            method_counts["backbone"],

        "bovw_features":
            method_counts["bovw"]
    }

    save_json(
        folder / "summary.json",
        result
    )

    # ------------------------------------------
    # Display results
    # ------------------------------------------

    print("\n--- mRMR RESULTS ---")

    print(
        "TRAIN selected features:",
        X_train_selected.shape
    )

    print(
        "VAL selected features:",
        X_val_selected.shape
    )

    print("Classifier K:", classifier_k)

    print("Distance:", metric)

    print(
        "Correct predictions:",
        scores["correct_predictions"]
    )

    print(
        "VAL accuracy:",
        f"{scores['accuracy_percent']:.2f}%"
    )

    print(
        "VAL macro-F1:",
        f"{scores['macro_f1']:.4f}"
    )

    print(
        "Selection time:",
        f"{selection_time:.4f} seconds"
    )

    print(
        "Prediction time/image:",
        f"{scores['prediction_ms_per_image']:.4f} ms"
    )

    print(
        "Feature reduction:",
        f"{reduction:.2f}%"
    )

    print("\nSelected features per method:")

    for method, count in method_counts.items():

        print(f"{method}: {count}")

    print("\nFirst 10 selected features:")

    print(
        selected_table[[
            "selection_rank",
            "original_index",
            "name",
            "source_method"
        ]].head(10).to_string(index=False)
    )

    return result


# ==================================================
# 7. ACCURACY COMPARISON FIGURE
# ==================================================

def save_accuracy_figure(
    table,
    baseline_accuracy,
    best_count
):

    fig, ax = plt.subplots(
        figsize=(9, 6),
        constrained_layout=True
    )

    counts = table[
        "selected_feature_count"
    ]

    accuracies = table[
        "val_accuracy_percent"
    ]

    ax.plot(
        counts,
        accuracies,
        marker="o",
        linewidth=2,
        markersize=8,
        color="steelblue",
        label="mRMR + fixed K-NN"
    )

    ax.axhline(
        baseline_accuracy,
        color="gray",
        linestyle="--",
        label="ALL without feature selection"
    )

    selected = table[
        table["selected_feature_count"] == best_count
    ]

    ax.scatter(
        selected["selected_feature_count"],
        selected["val_accuracy_percent"],
        s=150,
        facecolors="none",
        edgecolors="green",
        linewidths=2,
        zorder=5,
        label="Selected feature count"
    )

    for count, accuracy in zip(
        counts, accuracies
    ):

        ax.annotate(
            f"{accuracy:.2f}%",
            (count, accuracy),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center"
        )

    ax.set_xlabel(
        "Number of selected features"
    )

    ax.set_ylabel(
        "VAL accuracy (%)"
    )

    ax.set_title(
        "mRMR Feature Selection - Validation"
    )

    ax.set_xticks(FEATURE_COUNTS)

    ax.set_ylim(0, 105)

    ax.grid(alpha=0.25)

    ax.legend()

    fig.savefig(
        RESULTS_DIR / "mrmr_accuracy_vs_k.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==================================================
# 8. SELECTED FEATURES PER METHOD FIGURE
# ==================================================

def save_distribution_figure(table):

    fig, ax = plt.subplots(
        figsize=(9, 6),
        constrained_layout=True
    )

    x = np.arange(len(table))

    handcrafted = table[
        "handcrafted_features"
    ].to_numpy()

    backbone = table[
        "backbone_features"
    ].to_numpy()

    bovw = table[
        "bovw_features"
    ].to_numpy()

    ax.bar(
        x,
        handcrafted,
        label="Handcrafted"
    )

    ax.bar(
        x,
        backbone,
        bottom=handcrafted,
        label="ViT Backbone"
    )

    ax.bar(
        x,
        bovw,
        bottom=handcrafted + backbone,
        label="BoVW"
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        table["selected_feature_count"]
    )

    ax.set_xlabel(
        "Number of selected features"
    )

    ax.set_ylabel(
        "Feature count"
    )

    ax.set_title(
        "mRMR Selected Features per Method"
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.2
    )

    fig.savefig(
        RESULTS_DIR
        / "mrmr_selected_features_distribution.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==================================================
# 9. MAIN
# ==================================================

def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 65)

    print("mRMR FEATURE SELECTION - ALL FEATURES")

    print("=" * 65)

    package_version = version(
        "mrmr-selection"
    )

    print(
        "mRMR package version:",
        package_version
    )

    # ------------------------------------------
    # Load selected ALL classifier setting
    # ------------------------------------------

    best_settings = load_json(
        GRID_DIR / "best_knn_settings.json"
    )

    all_setting = best_settings["all"]

    classifier_k = int(
        all_setting["k"]
    )

    metric = all_setting["metric"]

    baseline_accuracy = float(
        all_setting["val_accuracy_percent"]
    )

    print("Fixed classifier K:", classifier_k)

    print("Fixed distance:", metric)

    print(
        "ALL baseline accuracy:",
        f"{baseline_accuracy:.2f}%"
    )

    print(
        "Candidate feature counts:",
        FEATURE_COUNTS
    )

    # ------------------------------------------
    # Load TRAIN and VAL only
    # ------------------------------------------

    X_train, y_train = load_feature_split(
        "all", "train"
    )

    X_val, y_val = load_feature_split(
        "all", "val"
    )

    assert X_train.shape[0] == 2944

    assert X_val.shape == (736, X_train.shape[1])

    dictionary, feature_names = (
        load_feature_dictionary()
    )

    print("TRAIN shape:", X_train.shape)

    print("VAL shape:", X_val.shape)

    # ------------------------------------------
    # Record selector configuration
    # ------------------------------------------

    configuration = {

        "package": "mrmr-selection",

        "version": package_version,

        "function": "mrmr_classif",

        "relevance": "ANOVA F-statistic",

        "redundancy":
            "Absolute Pearson correlation",

        "redundancy_floor": 0.001,

        "redundancy_aggregation": "mean",

        "score": "F-statistic / mean redundancy",

        "fit_split": "TRAIN",

        "selection_split": "VAL",

        "input_feature_set": "all",

        "original_feature_count":
            X_train.shape[1],

        "candidate_feature_counts":
            list(FEATURE_COUNTS),

        "classifier_k": classifier_k,

        "metric": metric,

        "standardization":
            "After selection, fit on TRAIN only",

        "n_jobs": N_JOBS
    }

    save_json(
        RESULTS_DIR / "configuration.json",
        configuration
    )

    # ------------------------------------------
    # Evaluate each feature count
    # independently to measure selection time
    # ------------------------------------------

    records = []

    best = None

    for feature_count in FEATURE_COUNTS:

        result = evaluate_mrmr(
            X_train,
            y_train,
            X_val,
            y_val,
            dictionary,
            feature_names,
            feature_count,
            classifier_k,
            metric
        )

        records.append(result)

        # Maximum VAL accuracy.
        # Ties retain the smaller feature count.

        if (
            best is None
            or result["correct_predictions"]
            > best["correct_predictions"]
        ):

            best = result.copy()

        pd.DataFrame(records).to_csv(
            RESULTS_DIR / "table_1_4_mrmr_val.csv",
            index=False
        )

    # ------------------------------------------
    # Final validation table
    # ------------------------------------------

    best_count = best["selected_feature_count"]

    table = pd.DataFrame(records)

    table["selected"] = (
        table["selected_feature_count"] == best_count
    )

    table.to_csv(
        RESULTS_DIR / "table_1_4_mrmr_val.csv",
        index=False
    )

    best["baseline_val_accuracy_percent"] = (
        baseline_accuracy
    )

    best["accuracy_change_percentage_points"] = (
        best["val_accuracy_percent"]
        - baseline_accuracy
    )

    best["selected_indices_file"] = (
        f"k_{best_count}/selected_indices.npy"
    )

    best["test_classification_performed"] = False

    save_json(
        RESULTS_DIR / "best_mrmr_settings.json",
        best
    )

    # ------------------------------------------
    # Save figures
    # ------------------------------------------

    save_accuracy_figure(
        table,
        baseline_accuracy,
        best_count
    )

    save_distribution_figure(table)

    # ------------------------------------------
    # Display final results
    # ------------------------------------------

    print("\n" + "=" * 65)

    print("FINAL mRMR VALIDATION COMPARISON")

    print("=" * 65)

    columns = [

        "selected_feature_count",

        "val_accuracy_percent",

        "val_macro_f1",

        "selection_seconds",

        "handcrafted_features",

        "backbone_features",

        "bovw_features",

        "selected"
    ]

    print(
        table[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n--- SELECTED CONFIGURATION ---")

    print(
        "Selected feature count:",
        best_count
    )

    print("Classifier K:", classifier_k)

    print("Distance:", metric)

    print(
        "Baseline ALL VAL accuracy:",
        f"{baseline_accuracy:.2f}%"
    )

    print(
        "Best mRMR VAL accuracy:",
        f"{best['val_accuracy_percent']:.2f}%"
    )

    print(
        "Feature reduction:",
        f"{best['feature_reduction_percent']:.2f}%"
    )

    print("\n" + "=" * 65)

    print("mRMR EXPERIMENTS COMPLETED")

    print("TEST classification: NOT PERFORMED")

    print("Results saved to:", RESULTS_DIR)

    print("=" * 65)


if __name__ == "__main__":

    main()
