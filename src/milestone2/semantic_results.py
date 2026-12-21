
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from src.milestone2.datasets import (
    PROJECT_ROOT,
    IMAGENET_MEAN,
    IMAGENET_STD
)

from src.milestone2.semantic_dataset import (
    SemanticSegmentationDataset,
    CLASS_NAMES
)


# ============================================================
# 1. Paths and settings
# ============================================================

ROOT = (
    PROJECT_ROOT
    / "results"
    / "milestone2"
    / "semantic_segmentation"
)

EVALUATION = ROOT / "final_evaluation"

OUTPUT = ROOT / "semantic_final"

TABLES = OUTPUT / "tables"

FIGURES = OUTPUT / "figures"

CURVES = FIGURES / "learning_curves"

for folder in [TABLES, FIGURES, CURVES]:

    folder.mkdir(parents=True, exist_ok=True)


METRICS = {
    "mean_iou": "Mean IoU",
    "pet_iou": "Pet IoU",
    "background_iou": "Background IoU",
    "border_iou": "Border IoU",
    "pixel_accuracy": "Pixel Accuracy"
}

COLORS = np.array([
    [0.15, 0.75, 0.35],
    [0.15, 0.35, 0.85],
    [1.00, 0.80, 0.10]
])

CMAP = ListedColormap(COLORS)


def save_figure(fig, path):

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 2. Load official results
# ============================================================

def load_results():

    trials = pd.read_csv(
        ROOT
        / "trial_comparison"
        / "semantic_trial_results.csv"
    )

    selected = pd.read_csv(
        ROOT
        / "trial_comparison"
        / "best_semantic_configuration.csv"
    )

    assert len(trials) == 4

    assert len(selected) == 1

    assert set(trials["trial"]) == {1, 2, 3, 4}

    selected = selected.iloc[0]

    summaries = []

    for split in ["val", "test"]:

        summary = pd.read_csv(
            EVALUATION / split / "summary.csv"
        ).iloc[0]

        assert summary["run_name"] == selected["run_name"]

        assert int(summary["best_epoch"]) == int(
            selected["best_epoch"]
        )

        expected = 736 if split == "val" else 3669

        assert int(summary["number_of_images"]) == expected

        summaries.append(summary.to_dict())

    final = pd.DataFrame(summaries)

    assert np.isclose(
        final.iloc[0]["mean_iou"],
        selected["best_val_mean_iou"],
        atol=1e-5
    )

    print("Official results verification: PASS")

    return trials, selected, final


# ============================================================
# 3. Generate Table 2.2
# ============================================================

def generate_tables(trials, selected, final):

    trial_table = trials.copy()

    trial_table["selected"] = (
        trial_table["run_name"] == selected["run_name"]
    )

    for column in [

        "best_val_mean_iou",
        "best_val_pet_iou",
        "best_val_background_iou",
        "best_val_border_iou",
        "best_val_pixel_accuracy"

    ]:

        trial_table[column] *= 100

    trial_table = trial_table[[
        "rank",
        "trial",
        "run_name",
        "learning_rate",
        "batch_size",
        "best_epoch",
        "epochs_completed",
        "best_val_mean_iou",
        "best_val_pet_iou",
        "best_val_background_iou",
        "best_val_border_iou",
        "best_val_pixel_accuracy",
        "training_time_s",
        "selected"
    ]]

    trial_table.columns = [

        "Rank",
        "Trial",
        "Run",
        "Learning Rate",
        "Batch Size",
        "Best Epoch",
        "Epochs Completed",
        "VAL Mean IoU (%)",
        "VAL Pet IoU (%)",
        "VAL Background IoU (%)",
        "VAL Border IoU (%)",
        "VAL Pixel Accuracy (%)",
        "Training Time (s)",
        "Selected"
    ]

    trial_table.to_csv(
        TABLES / "table_2_2_semantic_trials.csv",
        index=False
    )

    # Final selected model VAL and TEST results.

    rows = []

    for _, row in final.iterrows():

        record = {
            "Model": "U-Net ResNet34",
            "Split": row["split"],
            "Run": row["run_name"],
            "Learning Rate": row["learning_rate"],
            "Best Epoch": row["best_epoch"],
            "Batch Size": row["batch_size"],
            "Images": row["number_of_images"]
        }

        for key, label in METRICS.items():

            record[f"{label} (%)"] = 100 * row[key]

        record.update({

            "Mean Per-image Pet IoU (%)":
                100 * row["mean_per_image_pet_iou"],

            "Cross Entropy Loss":
                row["loss"],

            "Total Parameters":
                row["total_parameters"],

            "Trainable Parameters":
                row["trainable_parameters"],

            "Checkpoint Size (MiB)":
                row["checkpoint_size_mib"],

            "Training Time (s)":
                row["training_time_s"],

            "Inference Time (ms/image)":
                row["inference_time_ms_per_image"],

            "Inference Throughput (images/s)":
                row["inference_images_per_second"],

            "Empty Pet Masks":
                row["ground_truth_empty_pet_masks"],

            "Timing Scope":
                row["timing_scope"]
        })

        rows.append(record)

    final_table = pd.DataFrame(rows)

    final_table.to_csv(
        TABLES / "table_2_2_semantic_final.csv",
        index=False
    )

    print("\nTABLE 2.2 TRIALS: SAVED")

    print("TABLE 2.2 FINAL RESULTS: SAVED")

    print("\nFinal results:")

    print(
        final_table[[
            "Model",
            "Split",
            "Mean IoU (%)",
            "Pet IoU (%)",
            "Background IoU (%)",
            "Border IoU (%)",
            "Pixel Accuracy (%)"
        ]].to_string(index=False)
    )


# ============================================================
# 4. Learning curves for every trial
# ============================================================

def plot_learning_curves(trials):

    for _, trial in trials.iterrows():

        run_name = trial["run_name"]

        history = pd.read_csv(
            ROOT / run_name / "history.csv"
        )

        best_epoch = int(trial["best_epoch"])

        fig, axes = plt.subplots(
            2, 2,
            figsize=(12, 8)
        )

        # Loss

        axes[0, 0].plot(
            history["epoch"],
            history["train_loss"],
            label="TRAIN"
        )

        axes[0, 0].plot(
            history["epoch"],
            history["val_loss"],
            label="VAL"
        )

        axes[0, 0].set_title("Cross Entropy Loss")

        # Mean IoU

        axes[0, 1].plot(
            history["epoch"],
            100 * history["train_mean_iou"],
            label="TRAIN"
        )

        axes[0, 1].plot(
            history["epoch"],
            100 * history["val_mean_iou"],
            label="VAL"
        )

        axes[0, 1].set_title("Mean IoU")

        axes[0, 1].set_ylabel("IoU (%)")

        # Pixel accuracy

        axes[1, 0].plot(
            history["epoch"],
            100 * history["train_pixel_accuracy"],
            label="TRAIN"
        )

        axes[1, 0].plot(
            history["epoch"],
            100 * history["val_pixel_accuracy"],
            label="VAL"
        )

        axes[1, 0].set_title("Pixel Accuracy")

        axes[1, 0].set_ylabel("Accuracy (%)")

        # Per-class VAL IoU

        for key, name in [

            ("val_pet_iou", "Pet"),

            ("val_background_iou", "Background"),

            ("val_border_iou", "Border")

        ]:

            axes[1, 1].plot(
                history["epoch"],
                100 * history[key],
                label=name
            )

        axes[1, 1].set_title("Validation Per-class IoU")

        axes[1, 1].set_ylabel("IoU (%)")

        for ax in axes.flat:

            ax.axvline(
                best_epoch,
                color="black",
                linestyle="--",
                alpha=0.6,
                label=f"Best epoch: {best_epoch}"
            )

            ax.set_xlabel("Epoch")

            ax.grid(alpha=0.25)

            ax.legend(fontsize=8)

        fig.suptitle(
            f"{run_name} | LR = "
            f"{trial['learning_rate']:.1e}"
        )

        save_figure(
            fig,
            CURVES / f"{run_name}.png"
        )

        print(f"{run_name} learning curves: SAVED")


# ============================================================
# 5. Learning rate comparison
# ============================================================

def plot_trial_comparison(trials, selected):

    ordered = trials.sort_values("learning_rate")

    labels = [
        f"{lr:.0e}"
        for lr in ordered["learning_rate"]
    ]

    values = (
        100 * ordered["best_val_mean_iou"]
    )

    colors = [

        "#319668"
        if name == selected["run_name"]
        else "#7298c3"

        for name in ordered["run_name"]
    ]

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        labels,
        values,
        color=colors
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%"
    )

    ax.set_ylim(0, 100)

    ax.set_xlabel("Learning Rate")

    ax.set_ylabel("Best VAL Mean IoU (%)")

    ax.set_title("Semantic Learning Rate Comparison")

    ax.grid(axis="y", alpha=0.25)

    save_figure(
        fig,
        FIGURES / "learning_rate_comparison.png"
    )

    print("Learning rate comparison: SAVED")


# ============================================================
# 6. VAL versus TEST comparison
# ============================================================

def plot_final_comparison(final):

    val = final.loc[
        final["split"] == "VAL"
    ].iloc[0]

    test = final.loc[
        final["split"] == "TEST"
    ].iloc[0]

    x = np.arange(len(METRICS))

    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 6))

    val_bars = ax.bar(
        x - width / 2,
        [100 * val[key] for key in METRICS],
        width,
        label="VAL"
    )

    test_bars = ax.bar(
        x + width / 2,
        [100 * test[key] for key in METRICS],
        width,
        label="TEST"
    )

    ax.bar_label(
        val_bars,
        fmt="%.2f",
        fontsize=8
    )

    ax.bar_label(
        test_bars,
        fmt="%.2f",
        fontsize=8
    )

    ax.set_xticks(
        x,
        list(METRICS.values()),
        rotation=15
    )

    ax.set_ylim(0, 108)

    ax.set_ylabel("Score (%)")

    ax.set_title("Selected U-Net: VAL versus TEST")

    ax.legend()

    ax.grid(axis="y", alpha=0.25)

    save_figure(
        fig,
        FIGURES / "val_vs_test_metrics.png"
    )

    print("VAL versus TEST comparison: SAVED")


# ============================================================
# 7. Confusion matrices
# ============================================================

def plot_confusion_matrix(split):

    dataframe = pd.read_csv(

        EVALUATION / split / "confusion_matrix.csv",

        index_col=0
    )

    matrix = dataframe.to_numpy()

    assert matrix.shape == (3, 3)

    expected_images = (
        736 if split == "val" else 3669
    )

    assert matrix.sum() == (
        expected_images * 256 * 256
    )

    normalized = (
        matrix / matrix.sum(axis=1, keepdims=True)
    ) * 100

    fig, ax = plt.subplots(figsize=(6, 5))

    plot = ax.imshow(
        normalized,
        cmap="Blues",
        vmin=0,
        vmax=100
    )

    for i in range(3):

        for j in range(3):

            ax.text(
                j,
                i,
                f"{normalized[i, j]:.2f}%",
                ha="center",
                va="center",
                color=(
                    "white"
                    if normalized[i, j] > 50
                    else "black"
                )
            )

    ax.set_xticks(
        range(3),
        CLASS_NAMES
    )

    ax.set_yticks(
        range(3),
        CLASS_NAMES
    )

    ax.set_xlabel("Predicted Class")

    ax.set_ylabel("Ground Truth Class")

    ax.set_title(
        f"{split.upper()} Normalized Confusion Matrix"
    )

    fig.colorbar(plot, ax=ax)

    save_figure(
        fig,
        FIGURES / f"{split}_confusion_matrix.png"
    )

    print(f"{split.upper()} confusion matrix: SAVED")


# ============================================================
# 8. Prediction visualizations
# ============================================================

def denormalize(image):

    mean = torch.tensor(
        IMAGENET_MEAN
    ).view(3, 1, 1)

    std = torch.tensor(
        IMAGENET_STD
    ).view(3, 1, 1)

    return (
        (image * std + mean)
        .clamp(0, 1)
        .permute(1, 2, 0)
        .numpy()
    )


def plot_predictions(split):

    dataset = SemanticSegmentationDataset(
        split,
        augment=False
    )

    records = pd.read_csv(
        EVALUATION / split / "per_image_pet_iou.csv"
    ).set_index("filename")

    assert len(records) == len(dataset)

    rng = np.random.default_rng(42)

    indices = rng.choice(
        len(dataset),
        size=6,
        replace=False
    )

    fig, axes = plt.subplots(
        6, 4,
        figsize=(14, 18)
    )

    for row, index in enumerate(indices):

        image, target = dataset[int(index)]

        filename = dataset.samples.iloc[
            int(index)
        ]["filename"]

        record = records.loc[filename]

        mask_path = (

            EVALUATION
            / split
            / "predicted_masks"
            / record["predicted_mask"]
        )

        with Image.open(mask_path) as source:

            prediction = np.array(source)

        target = target.numpy()

        rgb = denormalize(image)

        assert prediction.shape == target.shape

        assert np.isin(
            prediction,
            [0, 1, 2]
        ).all()

        overlay = (
            0.65 * rgb
            + 0.35 * COLORS[prediction]
        )

        axes[row, 0].imshow(rgb)

        axes[row, 0].set_title(
            filename,
            fontsize=9
        )

        axes[row, 1].imshow(
            target,
            cmap=CMAP,
            vmin=0,
            vmax=2,
            interpolation="nearest"
        )

        axes[row, 1].set_title("Ground Truth")

        axes[row, 2].imshow(
            prediction,
            cmap=CMAP,
            vmin=0,
            vmax=2,
            interpolation="nearest"
        )

        axes[row, 2].set_title(
            f"Prediction | Pet IoU: "
            f"{100 * record['pet_iou']:.2f}%"
        )

        axes[row, 3].imshow(
            np.clip(overlay, 0, 1)
        )

        axes[row, 3].set_title("Prediction Overlay")

        for ax in axes[row]:

            ax.axis("off")

    fig.suptitle(
        f"{split.upper()} Random Prediction Examples\n"
        "Green: Pet | Blue: Background | Yellow: Border"
    )

    save_figure(
        fig,
        FIGURES / f"{split}_predictions.png"
    )

    print(f"{split.upper()} predictions: SAVED")


# ============================================================
# 9. Pet IoU distribution and failure examples
# ============================================================

def plot_pet_iou_distribution():

    records = pd.read_csv(
        EVALUATION / "test" / "per_image_pet_iou.csv"
    )

    values = (
        records["pet_iou"].dropna() * 100
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.hist(
        values,
        bins=np.linspace(0, 100, 21),
        edgecolor="white"
    )

    ax.axvline(
        values.mean(),
        color="red",
        linestyle="--",
        label=f"Mean: {values.mean():.2f}%"
    )

    ax.set_xlabel("Per-image Pet IoU (%)")

    ax.set_ylabel("Number of TEST Images")

    ax.set_title("TEST Pet IoU Distribution")

    ax.legend()

    save_figure(
        fig,
        FIGURES / "test_pet_iou_distribution.png"
    )

    records.nsmallest(
        10,
        "pet_iou"
    ).to_csv(
        TABLES / "test_worst_10_pet_iou.csv",
        index=False
    )

    records.loc[
        records["ground_truth_pet_pixels"] == 0
    ].to_csv(
        TABLES / "test_empty_pet_masks.csv",
        index=False
    )

    print("TEST Pet IoU distribution: SAVED")

    print("Failure cases tables: SAVED")


# ============================================================
# 10. Performance versus computational cost
# ============================================================

def plot_accuracy_vs_cost(trials):

    fig, ax = plt.subplots(figsize=(8, 5))

    for _, row in trials.iterrows():

        training_minutes = (
            row["training_time_s"] / 60
        )

        miou = (
            100 * row["best_val_mean_iou"]
        )

        ax.scatter(
            training_minutes,
            miou,
            s=90
        )

        ax.annotate(
            f"Trial {int(row['trial'])}",
            (training_minutes, miou),
            xytext=(5, 7),
            textcoords="offset points"
        )

    ax.set_xlabel("Training Time (minutes)")

    ax.set_ylabel("Best VAL Mean IoU (%)")

    ax.set_title("Semantic Segmentation Performance vs Cost")

    ax.grid(alpha=0.3)

    ax.margins(0.15)

    save_figure(
        fig,
        FIGURES / "semantic_accuracy_vs_cost.png"
    )

    print("Performance versus cost: SAVED")


# ============================================================
# 11. Main
# ============================================================

def main():

    torch.set_num_threads(4)

    print("\n========================================")
    print("FINAL SEMANTIC RESULTS GENERATION")
    print("========================================")

    trials, selected, final = load_results()

    generate_tables(trials, selected, final)

    plot_learning_curves(trials)

    plot_trial_comparison(trials, selected)

    plot_final_comparison(final)

    for split in ["val", "test"]:

        plot_confusion_matrix(split)

        plot_predictions(split)

    plot_pet_iou_distribution()

    plot_accuracy_vs_cost(trials)

    print("\nCSV tables:", len(list(
        TABLES.glob("*.csv")
    )))

    print("PNG figures:", len(list(
        FIGURES.rglob("*.png")
    )))

    print("\nOutput directory:", OUTPUT)

    print("\nALL FINAL SEMANTIC RESULTS GENERATED")


if __name__ == "__main__":

    main()
