
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from PIL import Image

from src.milestone2.datasets import (
    PROJECT_ROOT,
    IMAGES_DIR
)


# ============================================================
# 1. Paths
# ============================================================

ROOT = PROJECT_ROOT / "results" / "milestone2"

TRAINING_ROOT = ROOT / "classification"

EVALUATION_ROOT = ROOT / "classification_evaluation"

RANDOM_ROOT = ROOT / "random_search"

OUTPUT_ROOT = ROOT / "classification_final"

TABLES_DIR = OUTPUT_ROOT / "tables"

FIGURES_DIR = OUTPUT_ROOT / "figures"

CURVES_DIR = FIGURES_DIR / "learning_curves"

CONFUSION_DIR = FIGURES_DIR / "confusion_matrices"

TUNING_DIR = FIGURES_DIR / "hyperparameters"

PREDICTIONS_DIR = FIGURES_DIR / "predictions"


for directory in [
    TABLES_DIR,
    FIGURES_DIR,
    CURVES_DIR,
    CONFUSION_DIR,
    TUNING_DIR,
    PREDICTIONS_DIR
]:

    directory.mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# 2. Load final evaluation results
# ============================================================

def load_evaluation_results():

    val = pd.read_csv(
        EVALUATION_ROOT / "val" / "summary.csv"
    )

    test = pd.read_csv(
        EVALUATION_ROOT / "test" / "summary.csv"
    )

    assert len(val) == 4
    assert len(test) == 4

    assert set(val["run_name"]) == set(test["run_name"])

    assert (val["number_of_images"] == 736).all()

    assert (test["number_of_images"] == 3669).all()

    merged = test.merge(
        val[[
            "run_name",
            "accuracy",
            "macro_f1"
        ]],
        on="run_name",
        suffixes=("_test", "_val"),
        validate="one_to_one"
    )

    return merged


# ============================================================
# 3. Table 2.1 — Classifier comparison
# ============================================================

def generate_comparison_table(data):

    table = pd.DataFrame({

        "Model":
            data["model"],

        "Run":
            data["run_name"],

        "VAL Accuracy (%)":
            100 * data["accuracy_val"],

        "TEST Accuracy (%)":
            100 * data["accuracy_test"],

        "VAL Macro-F1":
            data["macro_f1_val"],

        "TEST Macro-F1":
            data["macro_f1_test"],

        "Total Parameters":
            data["total_parameters"],

        "Trainable Parameters":
            data["trainable_parameters"],

        "Checkpoint Size (MiB)":
            data["checkpoint_size_mib"],

        "Training Time (s)":
            data["training_time_s"],

        "Inference Time (ms/image)":
            data["inference_time_ms_per_image"],

        "Correct TEST Predictions":
            data["correct_predictions"],

        "Incorrect TEST Predictions":
            data["incorrect_predictions"]
    })

    table.to_csv(
        TABLES_DIR / "table_2_1_classifiers_ml2.csv",
        index=False,
        float_format="%.6f"
    )

    print("ML2 classifier comparison: SAVED")

    return table


# ============================================================
# 4. Collect all 54 classification experiments
# ============================================================

def collect_all_experiments():

    run_names = []

    for model in [
        "efficientnet_b0",
        "swin_tiny",
        "convnext_tiny"
    ]:

        for trial in range(1, 9):

            run_names.append(
                f"{model}_trial_{trial:02d}"
            )

    for trial in range(1, 31):

        run_names.append(
            f"convnext_tiny_random_{trial:02d}"
        )

    records = []

    for run_name in run_names:

        directory = TRAINING_ROOT / run_name

        config = pd.read_csv(
            directory / "config.csv"
        ).iloc[0].to_dict()

        summary = pd.read_csv(
            directory / "summary.csv"
        ).iloc[0].to_dict()

        record = {
            **config,
            **summary,
            "run_name": run_name,
            "experiment_type": (
                "random_search"
                if "_random_" in run_name
                else "initial_grid_search"
            )
        }

        records.append(record)

    results = pd.DataFrame(records)

    assert len(results) == 54

    assert results["run_name"].is_unique

    results.to_csv(
        TABLES_DIR / "all_54_experiments.csv",
        index=False
    )

    print("All 54 experiments collected: PASS")

    return results


# ============================================================
# 5. Table 2.4 — Hyperparameter tuning
# ============================================================

def generate_tuning_tables(evaluation):

    trials = pd.read_csv(
        RANDOM_ROOT / "random_search_results.csv"
    )

    assert len(trials) == 30

    trials = trials.sort_values("random_trial")

    assert trials["random_trial"].tolist() == list(
        range(1, 31)
    )

    columns = [
        "random_trial",
        "run_name",
        "learning_rate",
        "batch_size",
        "weight_decay",
        "dropout",
        "unfreeze_stages",
        "best_epoch",
        "best_val_accuracy",
        "training_time_s"
    ]

    table = trials[columns].copy()

    table["VAL Accuracy (%)"] = (
        100 * table["best_val_accuracy"]
    )

    table = table.drop(
        columns="best_val_accuracy"
    )

    table.to_csv(
        TABLES_DIR / "table_2_4_random_trials.csv",
        index=False
    )

    best = pd.read_csv(
        RANDOM_ROOT / "best_configuration.csv"
    )

    selected_run = best.iloc[0]["run_name"]

    assert selected_run == "convnext_tiny_random_30"

    selected_eval = evaluation.loc[
        evaluation["run_name"] == selected_run
    ]

    assert len(selected_eval) == 1

    selected = best.copy()

    selected["TEST Accuracy (%)"] = (
        100 * selected_eval.iloc[0]["accuracy_test"]
    )

    selected["TEST Macro-F1"] = (
        selected_eval.iloc[0]["macro_f1_test"]
    )

    selected.to_csv(
        TABLES_DIR / "table_2_4_selected_configuration.csv",
        index=False
    )

    print("Hyperparameter tuning tables: SAVED")

    return trials


# ============================================================
# 6. Learning curves for all 54 experiments
# ============================================================

def generate_learning_curves(experiments):

    for _, row in experiments.iterrows():

        run_name = row["run_name"]

        history = pd.read_csv(
            TRAINING_ROOT
            / run_name
            / "history.csv"
        )

        best_epoch = int(row["best_epoch"])

        fig, axes = plt.subplots(
            1, 2,
            figsize=(12, 4.5)
        )

        # Accuracy curves

        axes[0].plot(
            history["epoch"],
            100 * history["train_accuracy"],
            label="TRAIN"
        )

        axes[0].plot(
            history["epoch"],
            100 * history["val_accuracy"],
            label="VAL"
        )

        axes[0].axvline(
            best_epoch,
            linestyle="--",
            label=f"Best epoch: {best_epoch}"
        )

        axes[0].set_xlabel("Epoch")

        axes[0].set_ylabel("Accuracy (%)")

        axes[0].set_title("Accuracy")

        axes[0].legend()

        axes[0].grid(alpha=0.25)

        # Loss curves

        axes[1].plot(
            history["epoch"],
            history["train_loss"],
            label="TRAIN"
        )

        axes[1].plot(
            history["epoch"],
            history["val_loss"],
            label="VAL"
        )

        axes[1].axvline(
            best_epoch,
            linestyle="--",
            label=f"Best epoch: {best_epoch}"
        )

        axes[1].set_xlabel("Epoch")

        axes[1].set_ylabel("Cross-entropy loss")

        axes[1].set_title("Loss")

        axes[1].legend()

        axes[1].grid(alpha=0.25)

        fig.suptitle(run_name)

        fig.tight_layout()

        fig.savefig(
            CURVES_DIR / f"{run_name}.png",
            dpi=180,
            bbox_inches="tight"
        )

        plt.close(fig)

    print("54 learning curve figures: SAVED")


# ============================================================
# 7. Confusion matrices
# ============================================================

def generate_confusion_matrices(evaluation):

    for _, row in evaluation.iterrows():

        run_name = row["run_name"]

        for split in ["val", "test"]:

            matrix_df = pd.read_csv(
                EVALUATION_ROOT
                / split
                / run_name
                / "confusion_matrix.csv",
                index_col=0
            )

            matrix = matrix_df.to_numpy()

            assert matrix.shape == (37, 37)

            normalized = matrix / np.maximum(
                matrix.sum(
                    axis=1,
                    keepdims=True
                ),
                1
            )

            fig, ax = plt.subplots(
                figsize=(13, 12)
            )

            image = ax.imshow(
                normalized,
                cmap="Blues",
                vmin=0,
                vmax=1,
                interpolation="nearest"
            )

            fig.colorbar(
                image,
                ax=ax,
                label="Fraction of actual class"
            )

            ax.set_xticks(range(37))

            ax.set_yticks(range(37))

            ax.set_xticklabels(
                matrix_df.columns,
                rotation=90,
                fontsize=8
            )

            ax.set_yticklabels(
                matrix_df.index,
                fontsize=8
            )

            ax.set_xlabel("Predicted breed")

            ax.set_ylabel("Actual breed")

            ax.set_title(
                f"{row['model']} — {split.upper()}\n"
                "Row-normalized confusion matrix"
            )

            fig.tight_layout()

            fig.savefig(
                CONFUSION_DIR
                / f"{run_name}_{split}.png",
                dpi=200,
                bbox_inches="tight"
            )

            plt.close(fig)

    print("8 confusion matrix figures: SAVED")


# ============================================================
# 8. Accuracy against each tuned hyperparameter
# ============================================================

def generate_hyperparameter_plots(trials):

    hyperparameters = [
        "learning_rate",
        "batch_size",
        "weight_decay",
        "dropout",
        "unfreeze_stages"
    ]

    rng = np.random.default_rng(42)

    for parameter in hyperparameters:

        values = sorted(
            trials[parameter].unique(),
            key=lambda x: (
                float(x)
                if str(x) != "all"
                else float("inf")
            )
        )

        fig, ax = plt.subplots(
            figsize=(7, 5)
        )

        for position, value in enumerate(values):

            selected = trials.loc[
                trials[parameter] == value
            ]

            accuracy = (
                100 * selected["best_val_accuracy"]
            )

            jitter = rng.uniform(
                -0.08,
                0.08,
                len(selected)
            )

            ax.scatter(
                position + jitter,
                accuracy,
                alpha=0.75,
                label=(
                    "Individual trials"
                    if position == 0
                    else None
                )
            )

            ax.scatter(
                position,
                accuracy.mean(),
                marker="D",
                s=65,
                color="black",
                label=(
                    "Mean VAL accuracy"
                    if position == 0
                    else None
                )
            )

        ax.axhline(
            100 * 708 / 736,
            linestyle="--",
            label="Initial ConvNeXt baseline"
        )

        ax.set_xticks(range(len(values)))

        ax.set_xticklabels(
            [str(x) for x in values]
        )

        ax.set_xlabel(parameter)

        ax.set_ylabel("Best VAL accuracy (%)")

        ax.set_title(
            f"VAL Accuracy vs. {parameter}"
        )

        ax.legend()

        ax.grid(alpha=0.25)

        fig.tight_layout()

        fig.savefig(
            TUNING_DIR / f"{parameter}.png",
            dpi=200,
            bbox_inches="tight"
        )

        plt.close(fig)

    print("5 hyperparameter figures: SAVED")


# ============================================================
# 9. Final accuracy comparison
# ============================================================

def generate_accuracy_comparison(evaluation):

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    positions = np.arange(len(evaluation))

    width = 0.35

    ax.bar(
        positions - width / 2,
        100 * evaluation["accuracy_val"],
        width,
        label="VAL"
    )

    ax.bar(
        positions + width / 2,
        100 * evaluation["accuracy_test"],
        width,
        label="TEST"
    )

    ax.set_xticks(positions)

    ax.set_xticklabels(
        [
            "EfficientNet-B0",
            "Swin-Tiny",
            "ConvNeXt\nBefore tuning",
            "ConvNeXt\nAfter tuning"
        ]
    )

    ax.set_ylabel("Accuracy (%)")

    ax.set_ylim(0, 105)

    ax.set_title(
        "Milestone 2 classifier comparison"
    )

    for container in ax.containers:

        ax.bar_label(
            container,
            fmt="%.2f",
            fontsize=9
        )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "accuracy_comparison.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 10. Accuracy versus computational cost
# ============================================================

def generate_cost_plots(experiments, evaluation):

    # All 54 configurations: VAL accuracy vs training time

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    groups = [
        (
            "EfficientNet-B0",
            experiments["run_name"].str.startswith(
                "efficientnet"
            )
        ),
        (
            "Swin-Tiny",
            experiments["run_name"].str.startswith(
                "swin"
            )
        ),
        (
            "ConvNeXt initial",
            experiments["run_name"].str.startswith(
                "convnext_tiny_trial"
            )
        ),
        (
            "ConvNeXt random search",
            experiments["run_name"].str.startswith(
                "convnext_tiny_random"
            )
        )
    ]

    for name, mask in groups:

        group = experiments.loc[mask]

        ax.scatter(
            group["training_time_s"] / 60,
            100 * group["best_val_accuracy"],
            label=name,
            alpha=0.8
        )

    winner = experiments.loc[
        experiments["run_name"]
        == "convnext_tiny_random_30"
    ].iloc[0]

    ax.annotate(
        "Selected model",
        (
            winner["training_time_s"] / 60,
            100 * winner["best_val_accuracy"]
        ),
        xytext=(12, -20),
        textcoords="offset points",
        arrowprops={"arrowstyle": "->"}
    )

    ax.set_xlabel("Training time per run (minutes)")

    ax.set_ylabel("Best VAL accuracy (%)")

    ax.set_title(
        "Accuracy vs. training cost — all 54 ML2 trials"
    )

    ax.legend()

    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "all_trials_accuracy_vs_cost.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    # Selected models: TEST accuracy versus size and latency

    cost_metrics = [
        (
            "checkpoint_size_mib",
            "Checkpoint size (MiB)",
            "accuracy_vs_model_size.png"
        ),
        (
            "inference_time_ms_per_image",
            "Forward-pass time (ms/image)",
            "accuracy_vs_inference_time.png"
        )
    ]

    short_names = {
        "efficientnet_b0_trial_04": "EfficientNet",
        "swin_tiny_trial_02": "Swin",
        "convnext_tiny_trial_04": "ConvNeXt initial",
        "convnext_tiny_random_30": "ConvNeXt tuned"
    }

    for column, xlabel, filename in cost_metrics:

        fig, ax = plt.subplots(
            figsize=(8, 5)
        )

        for _, row in evaluation.iterrows():

            ax.scatter(
                row[column],
                100 * row["accuracy_test"],
                s=90,
                label=short_names[row["run_name"]]
            )

        ax.set_xlabel(xlabel)

        ax.set_ylabel("TEST accuracy (%)")

        ax.set_title("Accuracy versus computational cost")

        ax.legend()

        ax.grid(alpha=0.25)

        fig.tight_layout()

        fig.savefig(
            FIGURES_DIR / filename,
            dpi=200,
            bbox_inches="tight"
        )

        plt.close(fig)

    print("Accuracy versus cost figures: SAVED")


# ============================================================
# 11. Example predictions versus ground truth
# ============================================================

def generate_prediction_examples(evaluation):

    for _, row in evaluation.iterrows():

        run_name = row["run_name"]

        predictions = pd.read_csv(
            EVALUATION_ROOT
            / "test"
            / run_name
            / "predictions.csv"
        )

        correct_mask = (
            predictions["true_label"]
            == predictions["predicted_label"]
        )

        correct = predictions.loc[
            correct_mask
        ].head(3)

        incorrect = predictions.loc[
            ~correct_mask
        ].head(3)

        examples = pd.concat([
            correct,
            incorrect
        ])

        fig, axes = plt.subplots(
            2, 3,
            figsize=(12, 8)
        )

        for ax in axes.flat:

            ax.axis("off")

        for ax, (_, example) in zip(
            axes.flat,
            examples.iterrows()
        ):

            image_path = (
                IMAGES_DIR / example["filename"]
            )

            with Image.open(image_path) as source:

                image = source.convert("RGB")

            ax.imshow(image)

            is_correct = (
                example["true_label"]
                == example["predicted_label"]
            )

            ax.set_title(
                f"GT: {example['true_breed']}\n"
                f"Pred: {example['predicted_breed']}",
                fontsize=9,
                color="green" if is_correct else "red"
            )

        fig.suptitle(
            f"{row['model']}\n"
            "Selected correct and incorrect TEST examples"
        )

        fig.tight_layout()

        fig.savefig(
            PREDICTIONS_DIR / f"{run_name}.png",
            dpi=180,
            bbox_inches="tight"
        )

        plt.close(fig)

    print("Prediction example figures: SAVED")


# ============================================================
# 12. Main
# ============================================================

def main():

    print("\n========================================")
    print("FINAL CLASSIFICATION RESULTS")
    print("========================================")

    evaluation = load_evaluation_results()

    table = generate_comparison_table(evaluation)

    experiments = collect_all_experiments()

    trials = generate_tuning_tables(evaluation)

    generate_learning_curves(experiments)

    generate_confusion_matrices(evaluation)

    generate_hyperparameter_plots(trials)

    generate_accuracy_comparison(evaluation)

    generate_cost_plots(experiments, evaluation)

    generate_prediction_examples(evaluation)

    print("\n========== FINAL RESULTS ==========")

    print(
        table[[
            "Model",
            "VAL Accuracy (%)",
            "TEST Accuracy (%)",
            "TEST Macro-F1"
        ]].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nTables:", len(list(
        TABLES_DIR.glob("*.csv")
    )))

    print("Figures:", len(list(
        FIGURES_DIR.rglob("*.png")
    )))

    print("\nOutput directory:")

    print(OUTPUT_ROOT)

    print("\n========================================")

    print("ALL ML2 CLASSIFICATION RESULTS GENERATED")

    print("========================================")


if __name__ == "__main__":

    main()
