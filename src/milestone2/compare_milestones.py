
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from torch import nn
from torchvision.models import vit_b_16

from src.milestone2.datasets import PROJECT_ROOT


# ============================================================
# 1. Paths
# ============================================================

ML1 = PROJECT_ROOT / "results"

ML2 = ML1 / "milestone2"

FINAL = ML2 / "classification_final"

TABLES = FINAL / "tables"

OUTPUT = FINAL / "milestone_comparison"

OUTPUT.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. Load original Milestone 1 results
# ============================================================

def load_ml1():

    features = pd.read_csv(
        ML1 / "final_evaluation"
        / "table_1_2_feature_sets_final.csv"
    )

    grid = pd.read_csv(
        ML1 / "final_evaluation"
        / "table_1_3_knn_grid_final.csv"
    )

    mrmr = pd.read_csv(
        ML1 / "final_evaluation"
        / "table_1_4_mrmr_final.csv"
    )

    cost = pd.read_csv(
        ML1 / "computational_cost"
        / "table_1_5_computational_cost.csv"
    )

    preprocessing = pd.read_csv(
        ML1 / "preprocessing_experiments"
        / "table_1_1_preprocessing.csv"
    )

    vocabulary = pd.read_csv(
        ML1 / "bovw_experiments"
        / "vocabulary_comparison.csv"
    )

    return (
        features,
        grid,
        mrmr,
        cost,
        preprocessing,
        vocabulary
    )


# ============================================================
# 3. Complete Table 2.1
# ============================================================

def generate_final_table(features, cost):

    ml2 = pd.read_csv(
        TABLES / "table_2_1_classifiers_ml2.csv"
    )

    baseline = features.loc[
        features["feature_set"] == "backbone"
    ].iloc[0]

    assert int(baseline["best_k"]) == 9
    assert baseline["best_metric"] == "cosine"

    extraction = cost.loc[
        (cost["category"] == "feature_extraction")
        & (cost["feature_set"] == "backbone")
        & (cost["split"] == "TEST")
    ].iloc[0]

    # Reconstruct architecture only.
    # No pretrained download or training.

    backbone = vit_b_16(weights=None)

    backbone.heads = nn.Identity()

    parameter_count = sum(
        p.numel() for p in backbone.parameters()
    )

    parameter_size = sum(
        p.numel() * p.element_size()
        for p in backbone.parameters()
    ) / 1024**2

    del backbone

    feature_memory = (
        baseline["train_feature_memory_bytes"]
        / 1024**2
    )

    extraction_time = float(
        extraction["total_feature_ms_per_image"]
    )

    prediction_time = float(
        baseline["test_knn_prediction_ms_per_image"]
    )

    baseline_row = {
        "Model": "ML1 ViT-B/16 + KNN",
        "Run": "backbone_knn_k9_cosine",
        "VAL Accuracy (%)":
            baseline["val_knn_accuracy_percent"],
        "TEST Accuracy (%)":
            baseline["test_knn_accuracy_percent"],
        "VAL Macro-F1":
            baseline["val_knn_macro_f1"],
        "TEST Macro-F1":
            baseline["test_knn_macro_f1"],
        "Total Parameters": parameter_count,
        "Trainable Parameters": 0,
        "Checkpoint Size (MiB)": np.nan,
        "Estimated FP32 Parameter Size (MiB)":
            parameter_size,
        "Stored TRAIN Features (MiB)":
            feature_memory,
        "Training Time (s)": np.nan,
        "Inference Time (ms/image)": prediction_time,
        "Feature Processing (ms/image)":
            extraction_time,
        "Combined Measured Components (ms/image)":
            extraction_time + prediction_time,
        "Timing Scope":
            "CPU KNN on cached features",
        "Correct TEST Predictions":
            int(baseline["test_knn_correct_predictions"]),
        "Incorrect TEST Predictions":
            3669 - int(
                baseline["test_knn_correct_predictions"]
            )
    }

    ml2["Timing Scope"] = (
        "GPU FP16 autocast forward, batch 16"
    )

    final = pd.concat(
        [
            pd.DataFrame([baseline_row]),
            ml2
        ],
        ignore_index=True
    )

    final.to_csv(
        TABLES / "table_2_1_classifiers_complete.csv",
        index=False
    )

    print("\nCOMPLETE TABLE 2.1: SAVED")

    return final


# ============================================================
# 4. Compare TEST accuracy and Macro-F1
# ============================================================

def plot_final_comparison(final):

    names = [
        "ML1 ViT + KNN",
        "EfficientNet",
        "Swin",
        "ConvNeXt initial",
        "ConvNeXt tuned"
    ]

    for column, filename, ylabel in [
        (
            "TEST Accuracy (%)",
            "ml1_vs_ml2_accuracy.png",
            "TEST Accuracy (%)"
        ),
        (
            "TEST Macro-F1",
            "ml1_vs_ml2_macro_f1.png",
            "TEST Macro-F1"
        )
    ]:

        fig, ax = plt.subplots(figsize=(10, 5))

        bars = ax.bar(
            names,
            final[column]
        )

        ax.bar_label(bars, fmt="%.3f")

        ax.set_ylabel(ylabel)

        ax.set_ylim(
            0,
            105 if "Accuracy" in column else 1.05
        )

        ax.set_title("Milestone 1 vs. Milestone 2")

        ax.tick_params(axis="x", rotation=15)

        fig.tight_layout()

        fig.savefig(
            OUTPUT / filename,
            dpi=200
        )

        plt.close(fig)

    print("ML1 versus ML2 comparison: SAVED")


# ============================================================
# 5. All classification configurations
# ============================================================

def plot_all_configurations(features, grid, mrmr):

    experiments = pd.read_csv(
        TABLES / "all_54_experiments.csv"
    )

    one_nn = pd.DataFrame({
        "configuration": features["feature_set"],
        "method": "ML1 1-NN",
        "val_accuracy_percent":
            features["val_1nn_accuracy_percent"],
        "prediction_ms_per_image":
            features["val_1nn_prediction_ms_per_image"]
    })

    knn = pd.DataFrame({
        "configuration":
            grid["feature_set"]
            + "_k" + grid["k"].astype(str)
            + "_" + grid["metric"],
        "method": "ML1 K-NN",
        "val_accuracy_percent":
            grid["accuracy_percent"],
        "prediction_ms_per_image":
            grid["prediction_ms_per_image"]
    })

    selected = pd.DataFrame({
        "configuration":
            "mrmr_" + mrmr[
                "selected_feature_count"
            ].astype(str),
        "method": "ML1 mRMR + KNN",
        "val_accuracy_percent":
            mrmr["val_accuracy_percent"],
        "prediction_ms_per_image":
            mrmr["val_prediction_ms_per_image"]
    })

    ml1_configs = pd.concat(
        [one_nn, knn, selected],
        ignore_index=True
    )

    ml1_configs.to_csv(
        OUTPUT / "ml1_classifier_configurations.csv",
        index=False
    )

    # Different cost definitions are shown separately.

    fig, axes = plt.subplots(
        1, 2,
        figsize=(15, 6)
    )

    for method, group in ml1_configs.groupby("method"):

        axes[0].scatter(
            group["prediction_ms_per_image"],
            group["val_accuracy_percent"],
            label=method,
            alpha=0.75
        )

    axes[0].set_xlabel(
        "Cached-feature prediction time (ms/image)"
    )

    axes[0].set_ylabel("VAL Accuracy (%)")

    axes[0].set_title(
        "ML1 — All classifier configurations"
    )

    axes[0].legend()
    axes[0].grid(alpha=0.25)

    groups = [
        ("EfficientNet", "efficientnet"),
        ("Swin", "swin"),
        ("ConvNeXt initial", "convnext_tiny_trial"),
        ("ConvNeXt random", "convnext_tiny_random")
    ]

    for name, prefix in groups:

        group = experiments.loc[
            experiments["run_name"].str.startswith(prefix)
        ]

        axes[1].scatter(
            group["training_time_s"] / 60,
            100 * group["best_val_accuracy"],
            label=name,
            alpha=0.75
        )

    axes[1].set_xlabel("Training time (minutes)")

    axes[1].set_ylabel("VAL Accuracy (%)")

    axes[1].set_title("ML2 — All 54 training trials")

    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        OUTPUT / "all_configurations_accuracy_vs_cost.png",
        dpi=200
    )

    plt.close(fig)

    print("ML1 classifier configurations:", len(ml1_configs))
    print("ML2 classifier configurations:", len(experiments))


# ============================================================
# 6. ML1 preprocessing and vocabulary configurations
# ============================================================

def plot_ml1_other_configs(preprocessing, vocabulary):

    preprocessing = preprocessing.drop_duplicates(
        subset="experiment"
    ).copy()

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5)
    )

    axes[0].scatter(
        preprocessing["total_feature_processing_ms_per_image"],
        preprocessing["validation_accuracy_percent"]
    )

    axes[0].set_xlabel(
        "Feature processing time (ms/image)"
    )

    axes[0].set_ylabel("VAL Accuracy (%)")

    axes[0].set_title("ML1 preprocessing configurations")

    axes[1].scatter(
        vocabulary["vocabulary_training_seconds"],
        vocabulary["validation_accuracy_percent"]
    )

    for _, row in vocabulary.iterrows():

        axes[1].annotate(
            f"K={int(row['vocabulary_size'])}",
            (
                row["vocabulary_training_seconds"],
                row["validation_accuracy_percent"]
            )
        )

    axes[1].set_xlabel("Vocabulary training time (s)")

    axes[1].set_ylabel("VAL Accuracy (%)")

    axes[1].set_title("ML1 BoVW vocabulary configurations")

    fig.tight_layout()

    fig.savefig(
        OUTPUT / "ml1_preprocessing_and_bovw_cost.png",
        dpi=200
    )

    plt.close(fig)

    print("ML1 preprocessing and vocabulary plots: SAVED")


# ============================================================
# 7. ML1 baseline confusion matrix
# ============================================================

def plot_ml1_confusion():

    matrix = pd.read_csv(
        ML1 / "final_evaluation"
        / "backbone"
        / "test_confusion_knn.csv",
        index_col=0
    )

    values = matrix.to_numpy()

    assert values.shape == (37, 37)
    assert values.sum() == 3669

    normalized = values / np.maximum(
        values.sum(axis=1, keepdims=True),
        1
    )

    fig, ax = plt.subplots(figsize=(13, 12))

    image = ax.imshow(
        normalized,
        cmap="Blues",
        vmin=0,
        vmax=1
    )

    fig.colorbar(image, ax=ax)

    ax.set_xticks(range(37))
    ax.set_yticks(range(37))

    ax.set_xticklabels(
        matrix.columns,
        rotation=90,
        fontsize=8
    )

    ax.set_yticklabels(
        matrix.index,
        fontsize=8
    )

    ax.set_xlabel("Predicted breed")
    ax.set_ylabel("Actual breed")

    ax.set_title(
        "ML1 ViT-B/16 + KNN — TEST Confusion Matrix"
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT / "ml1_best_knn_confusion.png",
        dpi=200
    )

    plt.close(fig)

    print("ML1 baseline confusion matrix: SAVED")


# ============================================================
# 8. Main
# ============================================================

def main():

    print("\n========== MILESTONE COMPARISON ==========")

    (
        features,
        grid,
        mrmr,
        cost,
        preprocessing,
        vocabulary
    ) = load_ml1()

    final = generate_final_table(features, cost)

    plot_final_comparison(final)

    plot_all_configurations(features, grid, mrmr)

    plot_ml1_other_configs(preprocessing, vocabulary)

    plot_ml1_confusion()

    print(final[[
        "Model",
        "VAL Accuracy (%)",
        "TEST Accuracy (%)",
        "TEST Macro-F1"
    ]].to_string(index=False))

    print("\nOutput directory:", OUTPUT)

    print("\nALL MILESTONE COMPARISONS GENERATED")


if __name__ == "__main__":

    main()
