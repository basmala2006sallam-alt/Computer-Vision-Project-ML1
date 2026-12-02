from pathlib import Path
from importlib.metadata import version

import json
import os
import platform

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from notebooks.knn_grid_search import FEATURE_SETS


# ==================================================
# 1. PATHS
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

FEATURES_DIR = ROOT / "features"

FINAL_DIR = ROOT / "results" / "final_evaluation"

OUTPUT_DIR = ROOT / "results" / "computational_cost"

METHODS = {
    "handcrafted": "handcrafted_final",
    "backbone": "backbone_final",
    "bovw": "bovw_final"
}

SPLITS = ("train", "val", "test")


# ==================================================
# 2. HELPERS
# ==================================================

def load_json(path):

    with open(path, encoding="utf-8") as file:
        return json.load(file)


def save_json(path, data):

    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


def to_mib(number_of_bytes):

    return float(number_of_bytes / 1024**2)


def matrix_memory(folder, suffix, split):

    matrix = np.load(
        folder / f"X_{split}{suffix}.npy",
        mmap_mode="r"
    )

    return to_mib(matrix.nbytes)


# ==================================================
# 3. FEATURE EXTRACTION COST
# ==================================================

def collect_extraction_cost():

    records = []

    for method, folder_name in METHODS.items():

        folder = FEATURES_DIR / folder_name

        timings = load_json(
            folder / "extraction_timing.json"
        )

        suffix = (
            "_all_handcrafted"
            if method == "handcrafted"
            else ""
        )

        for timing in timings:

            split = timing["split"].lower()

            matrix = np.load(
                folder / f"X_{split}{suffix}.npy",
                mmap_mode="r"
            )

            preprocessing = timing[
                "preprocessing_ms_per_image"
            ]

            extraction = timing[
                "extraction_ms_per_image"
            ]

            records.append({

                "category": "feature_extraction",

                "feature_set": method,

                "split": split.upper(),

                "number_of_images": matrix.shape[0],

                "number_of_features": matrix.shape[1],

                "preprocessing_ms_per_image":
                    preprocessing,

                "extraction_ms_per_image":
                    extraction,

                "concatenation_ms_per_image": 0.0,

                "total_feature_ms_per_image":
                    preprocessing + extraction,

                "feature_matrix_memory_mib":
                    to_mib(matrix.nbytes),

                "device":
                    "GPU + CPU"
                    if method == "backbone"
                    else "CPU",

                "timing_note":
                    "Previously measured extraction"
            })

    # Combined ALL features
    all_folder = FEATURES_DIR / "all_final"

    all_timings = load_json(
        all_folder / "extraction_timing.json"
    )

    for timing in all_timings:

        split = timing["split"].lower()

        matrix = np.load(
            all_folder / f"X_{split}.npy",
            mmap_mode="r"
        )

        preprocessing = timing[
            "summed_preprocessing_ms_per_image"
        ]

        extraction = timing[
            "summed_extraction_ms_per_image"
        ]

        concatenation = timing[
            "concatenation_ms_per_image"
        ]

        records.append({

            "category": "feature_extraction",

            "feature_set": "all",

            "split": split.upper(),

            "number_of_images": matrix.shape[0],

            "number_of_features": matrix.shape[1],

            "preprocessing_ms_per_image":
                preprocessing,

            "extraction_ms_per_image":
                extraction,

            "concatenation_ms_per_image":
                concatenation,

            "total_feature_ms_per_image":
                preprocessing
                + extraction
                + concatenation,

            "feature_matrix_memory_mib":
                to_mib(matrix.nbytes),

            "device": "GPU + CPU",

            "timing_note":
                "Sum of measured method times "
                "and concatenation; not a single timed run"
        })

    table = pd.DataFrame(records)

    assert len(table) == 12

    return table


# ==================================================
# 4. FEATURE MATRIX MEMORY
# ==================================================

def collect_memory_cost():

    records = []

    for feature_set, configuration in FEATURE_SETS.items():

        folder_name, suffix, count = configuration

        folder = FEATURES_DIR / folder_name

        record = {

            "feature_set": feature_set,

            "number_of_features": count
        }

        total = 0.0

        for split in SPLITS:

            memory = matrix_memory(
                folder,
                suffix,
                split
            )

            record[f"{split}_memory_mib"] = memory

            total += memory

        record["total_memory_mib"] = total

        records.append(record)

    table = pd.DataFrame(records)

    assert len(table) == 9

    return table


# ==================================================
# 5. CLASSIFIER COST
# ==================================================

def collect_classifier_cost(
    feature_table,
    grid_table
):

    records = []

    # 1-NN cost on VAL and TEST
    for _, row in feature_table.iterrows():

        for split in ("val", "test"):

            records.append({

                "category": "classification",

                "feature_set": row["feature_set"],

                "number_of_features":
                    row["number_of_features"],

                "classifier": "1-NN",

                "k": 1,

                "metric": "euclidean",

                "split": split.upper(),

                "accuracy_percent":
                    row[f"{split}_1nn_accuracy_percent"],

                "macro_f1":
                    row[f"{split}_1nn_macro_f1"],

                "prediction_ms_per_image":
                    row[f"{split}_1nn_prediction_ms_per_image"],

                "device": "CPU"
            })

    # Every K-NN grid configuration on VAL
    for _, row in grid_table.iterrows():

        records.append({

            "category": "classification",

            "feature_set": row["feature_set"],

            "number_of_features":
                row["number_of_features"],

            "classifier": "K-NN",

            "k": row["k"],

            "metric": row["metric"],

            "split": "VAL",

            "accuracy_percent":
                row["accuracy_percent"],

            "macro_f1":
                row["macro_f1"],

            "prediction_ms_per_image":
                row["prediction_ms_per_image"],

            "selected": bool(row["selected"]),

            "device": "CPU"
        })

    # Only the selected K-NN settings on TEST
    for _, row in feature_table.iterrows():

        records.append({

            "category": "classification",

            "feature_set": row["feature_set"],

            "number_of_features":
                row["number_of_features"],

            "classifier": "K-NN",

            "k": row["best_k"],

            "metric": row["best_metric"],

            "split": "TEST",

            "accuracy_percent":
                row["test_knn_accuracy_percent"],

            "macro_f1":
                row["test_knn_macro_f1"],

            "prediction_ms_per_image":
                row["test_knn_prediction_ms_per_image"],

            "selected": True,

            "device": "CPU"
        })

    table = pd.DataFrame(records)

    assert len(table) == 99

    return table


# ==================================================
# 6. MRMR COST
# ==================================================

def collect_mrmr_cost(mrmr_table):

    records = []

    for _, row in mrmr_table.iterrows():

        for split in ("val", "test"):

            records.append({

                "category": "feature_selection",

                "feature_set": "mRMR",

                "number_of_features":
                    row["selected_feature_count"],

                "classifier": "K-NN",

                "k": row["classifier_k"],

                "metric": row["metric"],

                "split": split.upper(),

                "accuracy_percent":
                    row[f"{split}_accuracy_percent"],

                "macro_f1":
                    row[f"{split}_macro_f1"],

                "selection_seconds":
                    row["selection_seconds"],

                "prediction_ms_per_image":
                    row[f"{split}_prediction_ms_per_image"],

                "feature_reduction_percent":
                    row["feature_reduction_percent"],

                "train_memory_mib":
                    to_mib(
                        row["train_feature_memory_bytes"]
                    ),

                "feature_matrix_memory_mib":
                    to_mib(
                        row[f"{split}_feature_memory_bytes"]
                    ),

                "device": "CPU",

                "timing_note":
                    "Selection fitted on TRAIN once "
                    "per feature count; reused for TEST"
            })

    table = pd.DataFrame(records)

    assert len(table) == 6

    return table


# ==================================================
# 7. HARDWARE AND SOFTWARE
# ==================================================

def collect_hardware():

    hardware = {

        "operating_system": platform.platform(),

        "processor": platform.processor(),

        "logical_cpu_count": os.cpu_count(),

        "python_version": platform.python_version(),

        "numpy_version": np.__version__,

        "pandas_version": pd.__version__,

        "opencv_version": version("opencv-python")
            if has_package("opencv-python")
            else __import__("cv2").__version__,

        "scikit_learn_version":
            version("scikit-learn"),

        "torch_version": str(torch.__version__),

        "torchvision_version":
            version("torchvision"),

        "mrmr_version":
            version("mrmr-selection"),

        "cuda_available":
            torch.cuda.is_available(),

        "cuda_version":
            torch.version.cuda,

        "gpu":
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None,

        "gpu_memory_gib":
            torch.cuda.get_device_properties(0).total_memory
            / 1024**3
            if torch.cuda.is_available()
            else None,

        "measurement_note":
            "Current environment information; "
            "historical timings collected from saved experiments.",

        "original_backbone_hardware": load_json(
            FEATURES_DIR
            / "backbone_final"
            / "hardware.json"
        )
    }

    return hardware


def has_package(package_name):

    try:
        version(package_name)
        return True
    except Exception:
        return False


# ==================================================
# 8. ACCURACY VS PREDICTION COST
# ==================================================

def save_accuracy_cost_figure(
    classifier_cost,
    mrmr_cost
):

    fig, ax = plt.subplots(
        figsize=(12, 7),
        constrained_layout=True
    )

    val_grid = classifier_cost[
        (classifier_cost["split"] == "VAL")
        & (classifier_cost["classifier"] == "K-NN")
    ]

    for feature_set, group in val_grid.groupby(
        "feature_set"
    ):

        ax.scatter(

            group["prediction_ms_per_image"],

            group["accuracy_percent"],

            s=40,

            alpha=0.65,

            label=feature_set
        )

    baseline = classifier_cost[
        (classifier_cost["split"] == "VAL")
        & (classifier_cost["classifier"] == "1-NN")
    ]

    ax.scatter(
        baseline["prediction_ms_per_image"],
        baseline["accuracy_percent"],
        marker="x",
        color="gray",
        s=55,
        label="1-NN baselines"
    )

    selected = val_grid[
        val_grid["selected"] == True
    ]

    ax.scatter(
        selected["prediction_ms_per_image"],
        selected["accuracy_percent"],
        facecolors="none",
        edgecolors="black",
        s=130,
        linewidths=1.5,
        label="Selected K-NN settings"
    )

    reduced = mrmr_cost[
        mrmr_cost["split"] == "VAL"
    ]

    ax.scatter(
        reduced["prediction_ms_per_image"],
        reduced["accuracy_percent"],
        marker="D",
        s=90,
        color="black",
        label="mRMR"
    )

    for _, row in reduced.iterrows():

        ax.annotate(
            f"mRMR {int(row['number_of_features'])}",
            (
                row["prediction_ms_per_image"],
                row["accuracy_percent"]
            ),
            xytext=(6, 5),
            textcoords="offset points",
            fontsize=8
        )

    ax.set_xscale("log")

    ax.set_xlabel(
        "Prediction time per image (ms, log scale)"
    )

    ax.set_ylabel("VAL accuracy (%)")

    ax.set_title(
        "Accuracy versus Prediction Cost"
    )

    ax.set_ylim(0, 105)

    ax.grid(alpha=0.25)

    ax.legend(
        fontsize=8,
        ncol=2
    )

    fig.savefig(
        OUTPUT_DIR / "accuracy_vs_prediction_cost.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==================================================
# 9. FEATURE EXTRACTION COST FIGURE
# ==================================================

def save_extraction_cost_figure(table):

    test = table[
        table["split"] == "TEST"
    ]

    x = np.arange(len(test))

    fig, ax = plt.subplots(
        figsize=(10, 6),
        constrained_layout=True
    )

    preprocessing = test[
        "preprocessing_ms_per_image"
    ].to_numpy()

    extraction = test[
        "extraction_ms_per_image"
    ].to_numpy()

    concatenation = test[
        "concatenation_ms_per_image"
    ].to_numpy()

    ax.bar(
        x,
        preprocessing,
        label="Preprocessing"
    )

    ax.bar(
        x,
        extraction,
        bottom=preprocessing,
        label="Feature extraction"
    )

    ax.bar(
        x,
        concatenation,
        bottom=preprocessing + extraction,
        label="Concatenation"
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        test["feature_set"]
    )

    ax.set_ylabel("Time per image (ms)")

    ax.set_title(
        "Feature Extraction Cost - TEST Images"
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.25
    )

    fig.savefig(
        OUTPUT_DIR / "feature_extraction_cost.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==================================================
# 10. MAIN
# ==================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    summary = load_json(
        FINAL_DIR / "final_summary.json"
    )

    assert summary[
        "test_classification_performed"
    ]

    assert not summary[
        "test_used_for_tuning"
    ]

    feature_table = pd.read_csv(
        FINAL_DIR
        / "table_1_2_feature_sets_final.csv"
    )

    grid_table = pd.read_csv(
        FINAL_DIR
        / "table_1_3_knn_grid_final.csv"
    )

    mrmr_table = pd.read_csv(
        FINAL_DIR
        / "table_1_4_mrmr_final.csv"
    )

    assert len(feature_table) == 9

    assert len(grid_table) == 72

    assert len(mrmr_table) == 3

    extraction_cost = collect_extraction_cost()

    memory_cost = collect_memory_cost()

    classifier_cost = collect_classifier_cost(
        feature_table,
        grid_table
    )

    mrmr_cost = collect_mrmr_cost(
        mrmr_table
    )

    # Save detailed cost tables
    extraction_cost.to_csv(
        OUTPUT_DIR / "feature_extraction_cost.csv",
        index=False
    )

    memory_cost.to_csv(
        OUTPUT_DIR / "feature_memory_cost.csv",
        index=False
    )

    classifier_cost.to_csv(
        OUTPUT_DIR / "classifier_cost.csv",
        index=False
    )

    mrmr_cost.to_csv(
        OUTPUT_DIR / "mrmr_cost.csv",
        index=False
    )

    # Combine measurements into Table 1.5
    combined = pd.concat(
        [
            extraction_cost,
            classifier_cost,
            mrmr_cost
        ],
        ignore_index=True
    )

    combined.to_csv(
        OUTPUT_DIR / "table_1_5_computational_cost.csv",
        index=False
    )

    hardware = collect_hardware()

    save_json(
        OUTPUT_DIR / "hardware.json",
        hardware
    )

    save_accuracy_cost_figure(
        classifier_cost,
        mrmr_cost
    )

    save_extraction_cost_figure(
        extraction_cost
    )

    # Display extraction results
    print("\n" + "=" * 65)
    print("FEATURE EXTRACTION COST")
    print("=" * 65)

    print(
        extraction_cost[[
            "feature_set",
            "split",
            "number_of_features",
            "preprocessing_ms_per_image",
            "extraction_ms_per_image",
            "total_feature_ms_per_image",
            "feature_matrix_memory_mib"
        ]].round(4).to_string(index=False)
    )

    # Display memory results
    print("\n" + "=" * 65)
    print("FEATURE MATRIX MEMORY")
    print("=" * 65)

    print(
        memory_cost.round(4).to_string(index=False)
    )

    # Display selected TEST classifier costs
    print("\n" + "=" * 65)
    print("FINAL CLASSIFIER COST")
    print("=" * 65)

    final_cost = classifier_cost[
        classifier_cost["split"] == "TEST"
    ]

    print(
        final_cost[[
            "feature_set",
            "classifier",
            "k",
            "metric",
            "accuracy_percent",
            "prediction_ms_per_image"
        ]].round(4).to_string(index=False)
    )

    # Display mRMR cost
    print("\n" + "=" * 65)
    print("MRMR COMPUTATIONAL COST")
    print("=" * 65)

    print(
        mrmr_cost[[
            "number_of_features",
            "split",
            "selection_seconds",
            "accuracy_percent",
            "prediction_ms_per_image",
            "feature_matrix_memory_mib"
        ]].round(4).to_string(index=False)
    )

    # Display hardware
    print("\n" + "=" * 65)
    print("HARDWARE")
    print("=" * 65)

    print(
        json.dumps(hardware, indent=4)
    )

    print("\n" + "=" * 65)
    print("COMPUTATIONAL COST ANALYSIS COMPLETED")
    print("=" * 65)

    print("Extraction records:", len(extraction_cost))

    print("Memory records:", len(memory_cost))

    print("Classifier records:", len(classifier_cost))

    print("mRMR records:", len(mrmr_cost))

    print("Table 1.5 records:", len(combined))

    print("New TEST classifications: 0")

    print("Results saved to:", OUTPUT_DIR)


if __name__ == "__main__":

    main()
