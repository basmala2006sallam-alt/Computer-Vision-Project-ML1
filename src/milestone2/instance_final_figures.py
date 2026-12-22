import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.patches import FancyBboxPatch

from src.milestone2.datasets import PROJECT_ROOT


# ============================================================
# 1. Paths and plotting style
# ============================================================

ROOT = (
    PROJECT_ROOT
    / "results"
    / "milestone2"
    / "instance_segmentation"
)

COMPARISON_DIR = ROOT / "trial_comparison"

FINAL_DIR = ROOT / "instance_final"

FIGURES_DIR = FINAL_DIR / "figures"

BEST_RUN = "maskrcnn_resnet50_fpn_trial_09"

TEAL = "#0D9488"
NAVY = "#142B3A"
GRAY = "#94A3B8"
BLUE = "#2563EB"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "figure.facecolor": "white"
})


# ============================================================
# 2. Load experiment results
# ============================================================

def load_results():

    comparison = pd.read_csv(
        COMPARISON_DIR
        / "instance_trial_results.csv"
    )

    selected = pd.read_csv(
        COMPARISON_DIR
        / "best_instance_configuration.csv"
    ).iloc[0]

    history = pd.read_csv(
        ROOT
        / BEST_RUN
        / "history.csv"
    )

    final_metrics = pd.read_csv(
        FINAL_DIR
        / "tables"
        / "table_2_3_instance_final.csv"
    )

    assert len(comparison) == 10

    assert comparison["trial"].is_unique

    assert set(comparison["trial"]) == set(
        range(1, 11)
    )

    assert selected["run_name"] == BEST_RUN

    assert int(selected["best_epoch"]) == 11

    best = comparison.loc[
        comparison[
            "best_val_mask_ap50_95"
        ].idxmax()
    ]

    assert int(best["trial"]) == 9

    assert len(history) == 16

    assert set(final_metrics["split"]) == {
        "val", "test"
    }

    print("All 10 trials verified: PASS")
    print("Selected configuration: PASS")
    print("Training history: PASS")
    print("Final VAL and TEST metrics: PASS")

    return (
        comparison,
        selected,
        history,
        final_metrics
    )


# ============================================================
# 3. Save figure
# ============================================================

def save_figure(fig, filename):

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    path = FIGURES_DIR / filename

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(f"Saved: {filename}")


# ============================================================
# 4. Training loss
# ============================================================

def plot_training_loss(history, best_epoch):

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        history["epoch"],
        history["train_loss"],
        color=TEAL,
        marker="o",
        linewidth=2
    )

    ax.axvline(
        best_epoch,
        color=GRAY,
        linestyle="--",
        label=f"Best VAL epoch: {best_epoch}"
    )

    ax.set_title("Mask R-CNN Training Loss")

    ax.set_xlabel("Epoch")

    ax.set_ylabel("Total Training Loss")

    ax.legend()

    ax.grid(alpha=0.2)

    fig.tight_layout()

    save_figure(
        fig,
        "instance_training_loss.png"
    )


# ============================================================
# 5. Validation AP curves
# ============================================================

def plot_validation_ap(history, best_epoch):

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5)
    )

    settings = [
        (
            axes[0],
            "val_box_ap50",
            "val_box_ap50_95",
            "Bounding Box AP"
        ),
        (
            axes[1],
            "val_mask_ap50",
            "val_mask_ap50_95",
            "Instance Mask AP"
        )
    ]

    for ax, ap50, ap95, title in settings:

        ax.plot(
            history["epoch"],
            history[ap50] * 100,
            color=TEAL,
            marker="o",
            label="AP@0.50"
        )

        ax.plot(
            history["epoch"],
            history[ap95] * 100,
            color=BLUE,
            marker="s",
            label="AP@0.50:0.95"
        )

        ax.axvline(
            best_epoch,
            color=GRAY,
            linestyle="--",
            label="Selected epoch"
        )

        ax.set_title(title)

        ax.set_xlabel("Epoch")

        ax.set_ylabel("Average Precision (%)")

        ax.set_ylim(0, 105)

        ax.grid(alpha=0.2)

        ax.legend()

    fig.suptitle(
        "Mask R-CNN Validation Performance",
        fontsize=15,
        fontweight="bold"
    )

    fig.tight_layout()

    save_figure(
        fig,
        "instance_validation_ap.png"
    )


# ============================================================
# 6. Compare all 10 trials
# ============================================================

def plot_trial_comparison(comparison):

    ordered = comparison.sort_values(
        "best_val_mask_ap50_95",
        ascending=True
    )

    labels = [
        f"Trial {int(t):02d}"
        for t in ordered["trial"]
    ]

    values = (
        ordered["best_val_mask_ap50_95"]
        * 100
    )

    colors = [
        TEAL if int(t) == 9 else GRAY
        for t in ordered["trial"]
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.barh(
        labels,
        values,
        color=colors
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=5
    )

    ax.set_xlim(0, 90)

    ax.set_xlabel(
        "Validation Mask AP@0.50:0.95 (%)"
    )

    ax.set_title(
        "Instance Segmentation Trial Comparison"
    )

    ax.grid(axis="x", alpha=0.2)

    fig.tight_layout()

    save_figure(
        fig,
        "instance_trial_comparison.png"
    )


# ============================================================
# 7. Training time comparison
# ============================================================

def plot_training_time(comparison):

    ordered = comparison.sort_values(
        "trial"
    )

    labels = [
        f"T{int(t):02d}"
        for t in ordered["trial"]
    ]

    hours = (
        ordered["training_time_s"]
        / 3600
    )

    colors = [
        TEAL if int(t) == 9 else GRAY
        for t in ordered["trial"]
    ]

    fig, ax = plt.subplots(figsize=(11, 5))

    bars = ax.bar(
        labels,
        hours,
        color=colors
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=3
    )

    ax.set_title(
        "Recorded Training Time Across Trials"
    )

    ax.set_xlabel("Trial")

    ax.set_ylabel("Training time (hours)")

    ax.set_ylim(
        0,
        float(hours.max()) * 1.2
    )

    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    save_figure(
        fig,
        "instance_training_time.png"
    )


# ============================================================
# 8. Accuracy versus training cost
# ============================================================

def plot_accuracy_cost(comparison):

    fig, ax = plt.subplots(figsize=(9, 6))

    for _, row in comparison.iterrows():

        trial = int(row["trial"])

        x = row["training_time_s"] / 3600

        y = row["best_val_mask_ap50_95"] * 100

        ax.scatter(
            x,
            y,
            color=TEAL if trial == 9 else BLUE,
            s=120 if trial == 9 else 65
        )

        ax.annotate(
            f"T{trial:02d}",
            (x, y),
            xytext=(6, 5),
            textcoords="offset points"
        )

    ax.set_title(
        "Validation Mask AP vs Training Cost"
    )

    ax.set_xlabel(
        "Recorded training time (hours)"
    )

    ax.set_ylabel(
        "VAL Mask AP@0.50:0.95 (%)"
    )

    ax.grid(alpha=0.2)

    fig.tight_layout()

    save_figure(
        fig,
        "instance_accuracy_vs_cost.png"
    )


# ============================================================
# 9. Final VAL versus TEST metrics
# ============================================================

def plot_final_metrics(final_metrics):

    val = final_metrics.loc[
        final_metrics["split"] == "val"
    ].iloc[0]

    test = final_metrics.loc[
        final_metrics["split"] == "test"
    ].iloc[0]

    columns = [
        "box_ap50",
        "box_ap50_95",
        "mask_ap50",
        "mask_ap50_95"
    ]

    labels = [
        "Box AP50",
        "Box AP50:95",
        "Mask AP50",
        "Mask AP50:95"
    ]

    x = np.arange(len(columns))

    fig, ax = plt.subplots(figsize=(11, 6))

    bars1 = ax.bar(
        x - 0.18,
        [val[c] * 100 for c in columns],
        0.36,
        label="Validation",
        color=GRAY
    )

    bars2 = ax.bar(
        x + 0.18,
        [test[c] * 100 for c in columns],
        0.36,
        label="Test",
        color=TEAL
    )

    ax.bar_label(
        bars1,
        fmt="%.2f%%",
        padding=3
    )

    ax.bar_label(
        bars2,
        fmt="%.2f%%",
        padding=3
    )

    ax.set_xticks(x)

    ax.set_xticklabels(labels)

    ax.set_ylim(0, 115)

    ax.set_ylabel("Average Precision (%)")

    ax.set_title(
        "Final Mask R-CNN Performance"
    )

    ax.legend()

    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    save_figure(
        fig,
        "instance_final_val_test.png"
    )


# ============================================================
# 10. Architecture diagram
# ============================================================

def plot_architecture(selected):

    fig, ax = plt.subplots(
        figsize=(14, 10)
    )

    ax.set_xlim(0, 14)

    ax.set_ylim(0, 12)

    ax.axis("off")

    def box(
        x, y, w, h,
        text,
        color="#E8F4F2"
    ):

        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.08",
            facecolor=color,
            edgecolor=NAVY,
            linewidth=1.3
        )

        ax.add_patch(patch)

        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=10
        )

    def arrow(x1, y1, x2, y2):

        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops={
                "arrowstyle": "->",
                "color": NAVY,
                "lw": 1.5
            }
        )

    box(
        4.5, 10.5, 5, 1,
        "Original RGB Image\n"
        "Variable H x W"
    )

    box(
        4.5, 8.9, 5, 1,
        "Model Transform\n"
        "Min size = 512 | Max size = 768"
    )

    box(
        4.5, 7.3, 5, 1,
        "ResNet-50 Backbone\n"
        "Last 3 backbone stages trainable"
    )

    box(
        4.5, 5.7, 5, 1,
        "Feature Pyramid Network (FPN)"
    )

    box(
        0.7, 4, 3.6, 1,
        "Region Proposal Network\n"
        "Object proposals"
    )

    box(
        5, 4, 4, 1,
        "Multi-scale RoI Align"
    )

    box(
        2.4, 2.2, 4, 1,
        "Box Head\n"
        "Classification + Box Regression",
        "#E8EFFC"
    )

    box(
        8, 2.2, 4, 1,
        "Mask Head\n"
        "Instance Mask Prediction",
        "#E8EFFC"
    )

    box(
        3.5, 0.4, 7, 1,
        "Final Output\n"
        "Pet label, score, bounding box and mask"
    )

    arrow(7, 10.5, 7, 9.9)

    arrow(7, 8.9, 7, 8.3)

    arrow(7, 7.3, 7, 6.7)

    arrow(5.4, 5.7, 2.5, 5)

    arrow(7, 5.7, 7, 5)

    arrow(4.3, 4.5, 5, 4.5)

    arrow(6, 4, 4.4, 3.2)

    arrow(8, 4, 10, 3.2)

    arrow(4.4, 2.2, 5.5, 1.4)

    arrow(10, 2.2, 8.5, 1.4)

    ax.text(
        11.5,
        7.8,
        "Selected Trial 09\n"
        "Best epoch: 11\n"
        "LR: 3e-5\n"
        f"Parameters: "
        f"{int(selected['total_parameters']):,}",
        ha="center",
        va="center",
        fontsize=10,
        color=NAVY
    )

    ax.set_title(
        "Mask R-CNN ResNet50 FPN\n"
        "Simplified Selected Architecture",
        fontsize=17,
        fontweight="bold",
        pad=20
    )

    save_figure(
        fig,
        "instance_architecture.png"
    )


# ============================================================
# 11. Training curves for every trial
# ============================================================

def plot_all_training_curves(comparison):

    fig, axes = plt.subplots(
        1, 2,
        figsize=(15, 6)
    )

    for _, row in comparison.sort_values(
        "trial"
    ).iterrows():

        trial = int(row["trial"])

        history_path = (
            ROOT
            / row["run_name"]
            / "history.csv"
        )

        if not history_path.exists():

            raise FileNotFoundError(
                history_path
            )

        history = pd.read_csv(
            history_path
        )

        label = f"Trial {trial:02d}"

        width = 2.8 if trial == 9 else 1.2

        alpha = 1.0 if trial == 9 else 0.65

        color = TEAL if trial == 9 else None

        axes[0].plot(
            history["epoch"],
            history["train_loss"],
            label=label,
            linewidth=width,
            alpha=alpha,
            color=color
        )

        axes[1].plot(
            history["epoch"],
            history["val_mask_ap50_95"] * 100,
            label=label,
            linewidth=width,
            alpha=alpha,
            color=color
        )

    axes[0].set_title(
        "Training Loss — All Trials"
    )

    axes[0].set_ylabel("Training Loss")

    axes[1].set_title(
        "Validation Mask AP — All Trials"
    )

    axes[1].set_ylabel(
        "Mask AP@0.50:0.95 (%)"
    )

    for ax in axes:

        ax.set_xlabel("Epoch")

        ax.grid(alpha=0.2)

        ax.legend(
            fontsize=8,
            ncol=2
        )

    fig.tight_layout()

    save_figure(
        fig,
        "instance_all_training_curves.png"
    )


# ============================================================
# 12. Main
# ============================================================

def main():

    print("=" * 60)
    print("INSTANCE FINAL FIGURES")
    print("=" * 60)

    (
        comparison,
        selected,
        history,
        final_metrics
    ) = load_results()

    best_epoch = int(
        selected["best_epoch"]
    )

    plot_training_loss(
        history,
        best_epoch
    )

    plot_validation_ap(
        history,
        best_epoch
    )

    plot_trial_comparison(comparison)

    plot_training_time(comparison)

    plot_accuracy_cost(comparison)

    plot_final_metrics(final_metrics)

    plot_architecture(selected)

    plot_all_training_curves(comparison)

    print("\n" + "=" * 60)

    print("ALL 8 FINAL FIGURES GENERATED")

    print("Output directory:", FIGURES_DIR)

    print("=" * 60)


if __name__ == "__main__":

    main()