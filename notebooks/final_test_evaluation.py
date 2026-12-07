from pathlib import Path

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.feature_scaling import transform_features

from src.knn_classifier import (
    calculate_confusion_matrix,
    calculate_classification_metrics
)

from notebooks.knn_grid_search import (
    FEATURE_SETS,
    load_feature_split,
    evaluate_setting
)


# ==================================================
# 1. PATHS AND CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

FEATURES_DIR = ROOT / "features"

GRID_DIR = ROOT / "results" / "knn_grid_search"

MRMR_DIR = ROOT / "results" / "mrmr_experiments"

RESULTS_DIR = ROOT / "results" / "final_evaluation"

MRMR_COUNTS = (20, 50, 100)


# ==================================================
# 2. JSON HELPERS
# ==================================================

def load_json(path):

    with open(path, encoding="utf-8") as file:

        return json.load(file)


def save_json(path, data):

    with open(path, "w", encoding="utf-8") as file:

        json.dump(data, file, indent=4)


# ==================================================
# 3. CLASS NAMES
# ==================================================

def get_class_names(labels):

    samples = pd.read_csv(
        FEATURES_DIR
        / "all_final"
        / "train_samples.csv"
    )

    mapping = (
        samples[["class_id", "breed"]]
        .drop_duplicates()
        .set_index("class_id")["breed"]
        .to_dict()
    )

    return [
        mapping[label]
        for label in labels
    ]


# ==================================================
# 4. LOAD TRAIN-FITTED SCALER
# ==================================================

def apply_saved_scaler(
    X_train,
    X_test,
    scaler_folder
):

    mean = np.load(
        scaler_folder / "scaler_mean.npy"
    )

    scale = np.load(
        scaler_folder / "scaler_scale.npy"
    )

    assert mean.shape == (X_train.shape[1],)

    assert scale.shape == mean.shape

    assert np.all(np.isfinite(mean))

    assert np.all(np.isfinite(scale))

    assert np.all(scale > 0)

    X_train_scaled = transform_features(
        X_train,
        mean,
        scale
    )

    X_test_scaled = transform_features(
        X_test,
        mean,
        scale
    )

    assert np.all(np.isfinite(X_train_scaled))

    assert np.all(np.isfinite(X_test_scaled))

    return X_train_scaled, X_test_scaled


# ==================================================
# 5. SAVE CLASSIFICATION OUTPUTS
# ==================================================

def save_classification_outputs(
    folder,
    split,
    classifier,
    y_true,
    y_pred,
    labels
):

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save predictions
    np.save(
        folder / f"y_{split}_pred_{classifier}.npy",
        y_pred
    )

    # Calculate confusion matrix
    matrix = calculate_confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    assert matrix.sum() == len(y_true)

    np.save(
        folder / f"{split}_confusion_{classifier}.npy",
        matrix
    )

    class_names = get_class_names(labels)

    pd.DataFrame(
        matrix,
        index=class_names,
        columns=class_names
    ).to_csv(
        folder / f"{split}_confusion_{classifier}.csv"
    )

    # Save individual image predictions
    samples = pd.read_csv(
        FEATURES_DIR
        / "all_final"
        / f"{split}_samples.csv"
    )

    np.testing.assert_array_equal(
        samples["class_id"].to_numpy(),
        y_true
    )

    mapping = dict(
        zip(labels, class_names)
    )

    predictions_table = pd.DataFrame({

        "filename": samples["filename"],

        "actual_class_id": y_true,

        "actual_breed": samples["breed"],

        "predicted_class_id": y_pred,

        "predicted_breed": [
            mapping[label]
            for label in y_pred
        ],

        "correct": y_true == y_pred
    })

    predictions_table.to_csv(
        folder / f"{split}_predictions_{classifier}.csv",
        index=False
    )

    return matrix


# ==================================================
# 6. CONFUSION MATRIX VISUALIZATION
# ==================================================

def draw_confusion_matrix(
    ax,
    matrix,
    class_names,
    title
):

    row_sums = matrix.sum(
        axis=1,
        keepdims=True
    )

    normalized = np.divide(

        matrix.astype(float),

        row_sums,

        out=np.zeros_like(
            matrix,
            dtype=float
        ),

        where=row_sums > 0
    )

    heatmap = ax.imshow(
        normalized,
        cmap="Blues",
        vmin=0,
        vmax=1,
        interpolation="nearest"
    )

    positions = np.arange(
        len(class_names)
    )

    ax.set_xticks(positions)

    ax.set_yticks(positions)

    ax.set_xticklabels(
        class_names,
        rotation=90,
        fontsize=6
    )

    ax.set_yticklabels(
        class_names,
        fontsize=6
    )

    ax.set_xlabel("Predicted breed")

    ax.set_ylabel("Actual breed")

    ax.set_title(title)

    return heatmap


def save_confusion_figure(
    folder,
    name,
    matrices,
    labels
):

    class_names = get_class_names(labels)

    number_of_matrices = len(matrices)

    if number_of_matrices == 4:

        rows, cols = 2, 2

    else:

        rows, cols = 1, 2

    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(24, 11 * rows),
        constrained_layout=True
    )

    for ax, (title, matrix) in zip(
        axes.ravel(),
        matrices.items()
    ):

        heatmap = draw_confusion_matrix(
            ax,
            matrix,
            class_names,
            title
        )

        fig.colorbar(
            heatmap,
            ax=ax,
            fraction=0.046,
            pad=0.04
        )

    fig.suptitle(
        f"{name} - Row-Normalized Confusion Matrices",
        fontsize=16
    )

    fig.savefig(
        folder / "confusion_matrices.png",
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==================================================
# 7. FINAL EVALUATION FOR ONE FEATURE SET
# ==================================================

def evaluate_feature_set(
    feature_set,
    best_setting,
    validation_record
):

    print("\n" + "=" * 65)

    print("FINAL TEST:", feature_set)

    print("=" * 65)

    source_folder = GRID_DIR / feature_set

    output_folder = RESULTS_DIR / feature_set

    output_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    X_train, y_train = load_feature_split(
        feature_set,
        "train"
    )

    X_test, y_test = load_feature_split(
        feature_set,
        "test"
    )

    _, y_val = load_feature_split(
        feature_set,
        "val"
    )

    labels = np.unique(y_train)

    feature_count = X_train.shape[1]

    train_memory = int(X_train.nbytes)

    test_memory = int(X_test.nbytes)

    assert feature_count == (
        best_setting["number_of_features"]
    )

    assert feature_count == (
        validation_record["number_of_features"]
    )

    best_k = int(best_setting["k"])

    best_metric = best_setting["metric"]

    # Use previously saved TRAIN scaler
    X_train_scaled, X_test_scaled = (
        apply_saved_scaler(
            X_train,
            X_test,
            source_folder
        )
    )

    # ------------------------------------------
    # TEST 1-NN
    # ------------------------------------------

    scores_1nn, predictions_1nn = (
        evaluate_setting(
            X_train_scaled,
            y_train,
            X_test_scaled,
            y_test,
            k=1,
            metric="euclidean"
        )
    )

    # ------------------------------------------
    # TEST tuned K-NN
    # ------------------------------------------

    scores_knn, predictions_knn = (
        evaluate_setting(
            X_train_scaled,
            y_train,
            X_test_scaled,
            y_test,
            k=best_k,
            metric=best_metric
        )
    )

    # ------------------------------------------
    # Save TEST predictions and confusion matrices
    # ------------------------------------------

    test_cm_1nn = save_classification_outputs(
        output_folder,
        "test",
        "1nn",
        y_test,
        predictions_1nn,
        labels
    )

    test_cm_knn = save_classification_outputs(
        output_folder,
        "test",
        "knn",
        y_test,
        predictions_knn,
        labels
    )

    # ------------------------------------------
    # Reuse saved VAL predictions
    # ------------------------------------------

    val_predictions_1nn = np.load(
        source_folder / "y_val_pred_1nn.npy"
    )

    val_predictions_knn = np.load(
        source_folder / "y_val_pred_knn.npy"
    )

    val_cm_1nn = save_classification_outputs(
        output_folder,
        "val",
        "1nn",
        y_val,
        val_predictions_1nn,
        labels
    )

    val_cm_knn = save_classification_outputs(
        output_folder,
        "val",
        "knn",
        y_val,
        val_predictions_knn,
        labels
    )

    # ------------------------------------------
    # Verify saved VAL metrics
    # ------------------------------------------

    val_scores_1nn = calculate_classification_metrics(
        y_val,
        val_predictions_1nn,
        labels
    )

    val_scores_knn = calculate_classification_metrics(
        y_val,
        val_predictions_knn,
        labels
    )

    assert np.isclose(
        val_scores_1nn["accuracy"] * 100,
        validation_record["val_1nn_accuracy_percent"]
    )

    assert np.isclose(
        val_scores_knn["accuracy"] * 100,
        best_setting["val_accuracy_percent"]
    )

    # ------------------------------------------
    # Save confusion matrix figure
    # ------------------------------------------

    save_confusion_figure(
        output_folder,
        feature_set,
        {

            "VAL - 1-NN": val_cm_1nn,

            "VAL - Tuned K-NN": val_cm_knn,

            "TEST - 1-NN": test_cm_1nn,

            "TEST - Tuned K-NN": test_cm_knn
        },
        labels
    )

    # ------------------------------------------
    # Final feature-set summary
    # ------------------------------------------

    result = {

        **validation_record,

        "test_1nn_accuracy_percent":
            scores_1nn["accuracy_percent"],

        "test_1nn_macro_f1":
            scores_1nn["macro_f1"],

        "test_1nn_correct_predictions":
            scores_1nn["correct_predictions"],

        "test_knn_accuracy_percent":
            scores_knn["accuracy_percent"],

        "test_knn_macro_f1":
            scores_knn["macro_f1"],

        "test_knn_correct_predictions":
            scores_knn["correct_predictions"],

        "test_1nn_prediction_ms_per_image":
            scores_1nn["prediction_ms_per_image"],

        "test_knn_prediction_ms_per_image":
            scores_knn["prediction_ms_per_image"],

        "train_feature_memory_bytes":
            train_memory,

        "test_feature_memory_bytes":
            test_memory
    }

    print("Features:", feature_count)

    print("Selected K:", best_k)

    print("Selected distance:", best_metric)

    print(
        "TEST 1-NN accuracy:",
        f"{scores_1nn['accuracy_percent']:.2f}%"
    )

    print(
        "TEST 1-NN Macro-F1:",
        f"{scores_1nn['macro_f1']:.4f}"
    )

    print(
        "TEST K-NN accuracy:",
        f"{scores_knn['accuracy_percent']:.2f}%"
    )

    print(
        "TEST K-NN Macro-F1:",
        f"{scores_knn['macro_f1']:.4f}"
    )

    print(
        "TEST K-NN correct predictions:",
        scores_knn["correct_predictions"],
        "/",
        len(y_test)
    )

    return result


# ==================================================
# 8. FINAL MRMR EVALUATION
# ==================================================

def evaluate_mrmr(
    feature_count,
    validation_record,
    classifier_k,
    metric
):

    print("\n" + "=" * 65)

    print("FINAL MRMR TEST:", feature_count)

    print("=" * 65)

    source_folder = (
        MRMR_DIR / f"k_{feature_count}"
    )

    output_folder = (
        RESULTS_DIR
        / "mrmr"
        / f"k_{feature_count}"
    )

    output_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    X_train, y_train = load_feature_split(
        "all",
        "train"
    )

    X_test, y_test = load_feature_split(
        "all",
        "test"
    )

    _, y_val = load_feature_split(
        "all",
        "val"
    )

    labels = np.unique(y_train)

    # ------------------------------------------
    # Reuse previously selected feature indices
    # ------------------------------------------

    selected_indices = np.load(
        source_folder / "selected_indices.npy"
    )

    assert selected_indices.shape == (
        feature_count,
    )

    assert np.issubdtype(
        selected_indices.dtype,
        np.integer
    )

    assert len(np.unique(selected_indices)) == (
        feature_count
    )

    assert np.all(selected_indices >= 0)

    assert np.all(
        selected_indices < X_train.shape[1]
    )

    # Select original feature values
    X_train_selected = X_train[
        :, selected_indices
    ]

    X_test_selected = X_test[
        :, selected_indices
    ]

    test_memory = int(
        X_test_selected.nbytes
    )

    # Reuse saved TRAIN-fitted scaler
    X_train_scaled, X_test_scaled = (
        apply_saved_scaler(
            X_train_selected,
            X_test_selected,
            source_folder
        )
    )

    # ------------------------------------------
    # Fixed ALL classifier settings
    # ------------------------------------------

    assert int(
        validation_record["classifier_k"]
    ) == classifier_k

    assert validation_record["metric"] == metric

    scores, predictions = evaluate_setting(
        X_train_scaled,
        y_train,
        X_test_scaled,
        y_test,
        k=classifier_k,
        metric=metric
    )

    # ------------------------------------------
    # Save TEST confusion matrix
    # ------------------------------------------

    test_cm = save_classification_outputs(
        output_folder,
        "test",
        "knn",
        y_test,
        predictions,
        labels
    )

    # Reuse saved VAL predictions
    val_predictions = np.load(
        source_folder / "y_val_pred.npy"
    )

    val_cm = save_classification_outputs(
        output_folder,
        "val",
        "knn",
        y_val,
        val_predictions,
        labels
    )

    val_scores = calculate_classification_metrics(
        y_val,
        val_predictions,
        labels
    )

    assert np.isclose(
        val_scores["accuracy"] * 100,
        validation_record["val_accuracy_percent"]
    )

    save_confusion_figure(
        output_folder,
        f"mRMR - {feature_count} Features",
        {

            "VAL - K-NN": val_cm,

            "TEST - K-NN": test_cm
        },
        labels
    )

    # ------------------------------------------
    # Final mRMR summary
    # ------------------------------------------

    result = {

        **validation_record,

        "test_accuracy_percent":
            scores["accuracy_percent"],

        "test_macro_f1":
            scores["macro_f1"],

        "test_correct_predictions":
            scores["correct_predictions"],

        "test_prediction_total_seconds":
            scores["prediction_total_seconds"],

        "test_prediction_ms_per_image":
            scores["prediction_ms_per_image"],

        "test_feature_memory_bytes":
            test_memory
    }

    print("Selected features:", feature_count)

    print("Fixed K:", classifier_k)

    print("Distance:", metric)

    print(
        "TEST accuracy:",
        f"{scores['accuracy_percent']:.2f}%"
    )

    print(
        "TEST Macro-F1:",
        f"{scores['macro_f1']:.4f}"
    )

    print(
        "Correct predictions:",
        scores["correct_predictions"],
        "/",
        len(y_test)
    )

    return result


# ==================================================
# 9. COMPLETE TABLE 1.3
# ==================================================

def complete_grid_table(feature_table):

    grid = pd.read_csv(
        GRID_DIR / "table_1_3_knn_grid_val.csv"
    )

    assert len(grid) == 72

    selected_results = feature_table[[

        "feature_set",

        "best_k",

        "best_metric",

        "test_knn_accuracy_percent",

        "test_knn_macro_f1",

        "test_knn_prediction_ms_per_image"

    ]].rename(columns={

        "best_k": "k",

        "best_metric": "metric"
    })

    # TEST results only for VAL-selected settings
    grid = grid.merge(
        selected_results,
        on=["feature_set", "k", "metric"],
        how="left",
        validate="one_to_one"
    )

    assert grid[
        "test_knn_accuracy_percent"
    ].notna().sum() == 9

    grid.to_csv(
        RESULTS_DIR / "table_1_3_knn_grid_final.csv",
        index=False
    )


# ==================================================
# 10. FINAL FEATURE SET COMPARISON FIGURE
# ==================================================

def save_feature_comparison_figure(table):

    fig, ax = plt.subplots(
        figsize=(15, 7),
        constrained_layout=True
    )

    x = np.arange(len(table))

    width = 0.2

    columns = [

        ("val_1nn_accuracy_percent", "VAL 1-NN"),

        ("test_1nn_accuracy_percent", "TEST 1-NN"),

        ("val_knn_accuracy_percent", "VAL K-NN"),

        ("test_knn_accuracy_percent", "TEST K-NN")
    ]

    for i, (column, label) in enumerate(columns):

        bars = ax.bar(
            x + (i - 1.5) * width,
            table[column],
            width,
            label=label
        )

        ax.bar_label(
            bars,
            fmt="%.1f",
            fontsize=7,
            padding=2
        )

    ax.set_xticks(x)

    ax.set_xticklabels(
        table["feature_set"],
        rotation=30,
        ha="right"
    )

    ax.set_ylabel("Accuracy (%)")

    ax.set_title(
        "Final Classification Comparison"
    )

    ax.set_ylim(0, 108)

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.2
    )

    fig.savefig(
        RESULTS_DIR / "final_feature_comparison.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==================================================
# 11. FINAL MRMR COMPARISON FIGURE
# ==================================================

def save_mrmr_comparison_figure(
    table,
    all_result
):

    fig, ax = plt.subplots(
        figsize=(9, 6),
        constrained_layout=True
    )

    counts = table["selected_feature_count"]

    ax.plot(
        counts,
        table["val_accuracy_percent"],
        marker="o",
        label="VAL mRMR"
    )

    ax.plot(
        counts,
        table["test_accuracy_percent"],
        marker="s",
        label="TEST mRMR"
    )

    ax.axhline(
        all_result["val_knn_accuracy_percent"],
        linestyle="--",
        label="VAL ALL baseline"
    )

    ax.axhline(
        all_result["test_knn_accuracy_percent"],
        linestyle=":",
        label="TEST ALL baseline"
    )

    ax.set_xticks(MRMR_COUNTS)

    ax.set_xlabel(
        "Number of selected features"
    )

    ax.set_ylabel("Accuracy (%)")

    ax.set_title(
        "mRMR Final Evaluation"
    )

    ax.set_ylim(0, 105)

    ax.legend()

    ax.grid(alpha=0.25)

    fig.savefig(
        RESULTS_DIR / "final_mrmr_comparison.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==================================================
# 12. MAIN
# ==================================================

def main(reuse_unchanged=False):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    completion_file = (
        RESULTS_DIR / "final_summary.json"
    )

    if completion_file.exists() and not reuse_unchanged:

        print("Final TEST evaluation already completed.")

        print("Use the saved results in:", RESULTS_DIR)

        return

    print("=" * 65)

    print("FINAL TEST EVALUATION")

    print("=" * 65)

    print("All settings selected using VAL only.")

    print("No new tuning or feature selection.")

    # ------------------------------------------
    # Load previously fixed settings
    # ------------------------------------------

    best_settings = load_json(
        GRID_DIR / "best_knn_settings.json"
    )

    best_mrmr = load_json(
        MRMR_DIR / "best_mrmr_settings.json"
    )

    validation_table = pd.read_csv(
        GRID_DIR / "table_1_2_feature_sets_val.csv"
    )

    mrmr_validation = pd.read_csv(
        MRMR_DIR / "table_1_4_mrmr_val.csv"
    )

    assert set(best_settings) == set(FEATURE_SETS)

    assert len(validation_table) == 9

    assert validation_table["feature_set"].is_unique

    assert set(
        mrmr_validation["selected_feature_count"]
    ) == set(MRMR_COUNTS)

    assert len(mrmr_validation) == 3

    # ------------------------------------------
    # Evaluate nine feature sets
    # ------------------------------------------

    feature_results = []
    if reuse_unchanged:
        old_final = pd.read_csv(RESULTS_DIR / "table_1_2_feature_sets_final.csv")
        assert len(old_final) == 9
        completion_file.unlink(missing_ok=True)

    for feature_set in FEATURE_SETS:

        validation_record = (
            validation_table[
                validation_table["feature_set"]
                == feature_set
            ].iloc[0].to_dict()
        )

        if reuse_unchanged and feature_set not in ("bovw", "all"):
            result = old_final.loc[old_final["feature_set"] == feature_set].iloc[0].to_dict()
            assert int(result["best_k"]) == int(best_settings[feature_set]["k"])
            assert result["best_metric"] == best_settings[feature_set]["metric"]
            print("Reusing unchanged TEST results:", feature_set)
        else:
            result = evaluate_feature_set(feature_set, best_settings[feature_set], validation_record)

        feature_results.append(result)

        pd.DataFrame(feature_results).to_csv(
            RESULTS_DIR
            / "table_1_2_feature_sets_final.csv",
            index=False
        )

    feature_table = pd.DataFrame(
        feature_results
    )

    # ------------------------------------------
    # Complete Table 1.3
    # ------------------------------------------

    complete_grid_table(feature_table)

    # ------------------------------------------
    # Evaluate mRMR at 20, 50, 100 features
    # ------------------------------------------

    classifier_k = int(
        best_settings["all"]["k"]
    )

    metric = best_settings["all"]["metric"]

    mrmr_results = []

    for feature_count in MRMR_COUNTS:

        validation_record = (
            mrmr_validation[
                mrmr_validation["selected_feature_count"]
                == feature_count
            ].iloc[0].to_dict()
        )

        result = evaluate_mrmr(
            feature_count,
            validation_record,
            classifier_k,
            metric
        )

        mrmr_results.append(result)

        pd.DataFrame(mrmr_results).to_csv(
            RESULTS_DIR
            / "table_1_4_mrmr_final.csv",
            index=False
        )

    mrmr_table = pd.DataFrame(
        mrmr_results
    )

    # ------------------------------------------
    # Final figures
    # ------------------------------------------

    save_feature_comparison_figure(
        feature_table
    )

    all_result = feature_table[
        feature_table["feature_set"] == "all"
    ].iloc[0]

    save_mrmr_comparison_figure(
        mrmr_table,
        all_result
    )

    # ------------------------------------------
    # Print Table 1.2
    # ------------------------------------------

    print("\n" + "=" * 65)

    print("TABLE 1.2 - FINAL FEATURE SET COMPARISON")

    print("=" * 65)

    display_columns = [

        "feature_set",

        "number_of_features",

        "val_1nn_accuracy_percent",

        "test_1nn_accuracy_percent",

        "best_k",

        "best_metric",

        "val_knn_accuracy_percent",

        "test_knn_accuracy_percent",

        "test_knn_macro_f1"
    ]

    print(
        feature_table[display_columns]
        .round(4)
        .to_string(index=False)
    )

    # ------------------------------------------
    # Print Table 1.4
    # ------------------------------------------

    print("\n" + "=" * 65)

    print("TABLE 1.4 - FINAL MRMR COMPARISON")

    print("=" * 65)

    print(
        mrmr_table[[

            "selected_feature_count",

            "val_accuracy_percent",

            "test_accuracy_percent",

            "test_macro_f1",

            "selection_seconds",

            "handcrafted_features",

            "backbone_features",

            "bovw_features"

        ]].round(4).to_string(index=False)
    )

    # ------------------------------------------
    # Preserve model selection based on VAL
    # ------------------------------------------

    best_feature_set = feature_table.loc[
        feature_table[
            "val_knn_accuracy_percent"
        ].idxmax()
    ]

    chosen_count = int(
        best_mrmr["selected_feature_count"]
    )

    chosen_mrmr = mrmr_table[
        mrmr_table["selected_feature_count"]
        == chosen_count
    ].iloc[0]

    summary = {

        "selection_metric": "VAL accuracy",

        "best_feature_set": {

            "name":
                best_feature_set["feature_set"],

            "features":
                int(best_feature_set["number_of_features"]),

            "k":
                int(best_feature_set["best_k"]),

            "metric":
                best_feature_set["best_metric"],

            "val_accuracy_percent":
                float(best_feature_set["val_knn_accuracy_percent"]),

            "test_accuracy_percent":
                float(best_feature_set["test_knn_accuracy_percent"]),

            "test_macro_f1":
                float(best_feature_set["test_knn_macro_f1"])
        },

        "best_mrmr": {

            "selected_features": chosen_count,

            "k": classifier_k,

            "metric": metric,

            "val_accuracy_percent":
                float(chosen_mrmr["val_accuracy_percent"]),

            "test_accuracy_percent":
                float(chosen_mrmr["test_accuracy_percent"]),

            "test_macro_f1":
                float(chosen_mrmr["test_macro_f1"])
        },

        "test_1nn_experiments": 9,

        "test_knn_experiments": 9,

        "test_mrmr_experiments": 3,

        "test_used_for_tuning": False,

        "revision_reused_unchanged_test_results": reuse_unchanged,
        "prior_test_results_existed_before_method_revision": reuse_unchanged,

        "test_classification_performed": True
    }

    save_json(
        completion_file,
        summary
    )

    print("\n--- VAL-SELECTED BEST FEATURE SET ---")

    print(
        json.dumps(
            summary["best_feature_set"],
            indent=4
        )
    )

    print("\n--- VAL-SELECTED BEST MRMR ---")

    print(
        json.dumps(
            summary["best_mrmr"],
            indent=4
        )
    )

    print("\n" + "=" * 65)

    print("FINAL TEST EVALUATION COMPLETED")

    print("=" * 65)

    print("1-NN TEST experiments: 9")

    print("K-NN TEST experiments: 9")

    print("mRMR TEST experiments: 3")

    print("Total TEST experiments: 21")

    print("TEST used for tuning: NO")

    print("Results saved to:", RESULTS_DIR)

    print("=" * 65)


if __name__ == "__main__":

    main()
