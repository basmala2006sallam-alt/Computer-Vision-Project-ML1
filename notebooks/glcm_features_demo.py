from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.preprocessing import resize_bilinear

from src.glcm_features import (
    quantize_gray,
    calculate_glcm,
    extract_glcm_features,
    get_glcm_feature_names
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

IMAGE_SIZE = 128

LEVELS = 16

DISTANCES = (1, 2)

ANGLES = (0, 45, 90, 135)

STATISTICS = [
    "Contrast",
    "Homogeneity",
    "Energy",
    "Correlation",
    "Entropy"
]

FEATURE_COUNT = (
    len(DISTANCES)
    * len(ANGLES)
    * len(STATISTICS)
)

dataset = pd.read_csv(
    ROOT / "splits" / "dataset_manifest.csv"
)

train_data = dataset[
    dataset["split"] == "TRAIN"
]

breeds = [
    "Abyssinian",
    "Bengal",
    "beagle"
]

feature_names = get_glcm_feature_names(
    DISTANCES,
    ANGLES
)

records = []

glcm_examples = []


# ==================================================
# 2. PREPARE FIGURE
# ==================================================

fig, axes = plt.subplots(
    3, 4,
    figsize=(21, 12),
    constrained_layout=True
)


# ==================================================
# 3. PROCESS SAMPLE IMAGES
# ==================================================

for row, breed in enumerate(breeds):

    matches = train_data[
        train_data["breed"].str.lower()
        == breed.lower()
    ]

    if matches.empty:
        raise ValueError(
            f"Breed not found: {breed}"
        )

    sample = matches.iloc[0]

    image_path = (
        ROOT / "data" / "images"
        / sample["filename"]
    )

    image_bgr = cv2.imread(str(image_path))

    if image_bgr is None:
        raise ValueError(
            f"Cannot read: {image_path}"
        )

    image_rgb = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2RGB
    )

    # Baseline preprocessing
    image = resize_bilinear(
        image_rgb,
        IMAGE_SIZE,
        IMAGE_SIZE
    )

    # Convert to grayscale
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    # Quantize grayscale values
    quantized = quantize_gray(
        gray,
        LEVELS
    )

    # Calculate one GLCM for visualization
    matrix = calculate_glcm(
        quantized,
        levels=LEVELS,
        distance=1,
        angle=0,
        symmetric=True
    )

    glcm_examples.append(matrix)

    # Extract all 40 features
    features = extract_glcm_features(
        image,
        LEVELS,
        DISTANCES,
        ANGLES
    )

    assert features.shape == (FEATURE_COUNT,)

    assert np.all(np.isfinite(features))

    assert matrix.shape == (LEVELS, LEVELS)

    assert np.isclose(matrix.sum(), 1.0)

    # Convert vector to 8 rows x 5 statistics
    statistics_table = features.reshape(-1, 5)

    row_names = [
        f"d={d}, a={a}"
        for d in DISTANCES
        for a in ANGLES
    ]

    # Print results
    print("\n" + "=" * 60)

    print("Image:", sample["filename"])

    print("Breed:", sample["breed"])

    print("Image shape:", image.shape)

    print("Quantized image shape:", quantized.shape)

    print(
        "Quantized range:",
        quantized.min(),
        "to",
        quantized.max()
    )

    print("GLCM shape:", matrix.shape)

    print("GLCM probability sum:", matrix.sum())

    print("Feature vector shape:", features.shape)

    print("\nGLCM statistics:")

    table = pd.DataFrame(
        statistics_table,
        index=row_names,
        columns=STATISTICS
    )

    print(table.round(4).to_string())

    # Store feature vector
    record = {
        "filename": sample["filename"],
        "breed": sample["breed"],
        "class_id": sample["class_id"]
    }

    record.update(
        dict(zip(feature_names, features))
    )

    records.append(record)

    # ------------------------------------------
    # Column 1: RGB image
    # ------------------------------------------

    axes[row, 0].imshow(image)

    axes[row, 0].set_title(sample["breed"])

    axes[row, 0].axis("off")

    # ------------------------------------------
    # Column 2: Quantized image
    # ------------------------------------------

    axes[row, 1].imshow(
        quantized,
        cmap="gray",
        vmin=0,
        vmax=LEVELS - 1
    )

    axes[row, 1].set_title(
        "Quantized Grayscale (16 levels)"
    )

    axes[row, 1].axis("off")

    # ------------------------------------------
    # Column 4: GLCM statistics table
    # ------------------------------------------

    axes[row, 3].axis("off")

    axes[row, 3].set_title(
        "GLCM Statistics"
    )

    display_table = axes[row, 3].table(
        cellText=np.round(
            statistics_table, 3
        ),
        rowLabels=row_names,
        colLabels=[
            "Cont.",
            "Homog.",
            "Energy",
            "Corr.",
            "Entropy"
        ],
        cellLoc="center",
        loc="center"
    )

    display_table.auto_set_font_size(False)

    display_table.set_fontsize(9)

    display_table.scale(1, 1.7)


# ==================================================
# 4. DISPLAY GLCM MATRICES
# ==================================================

# Use the same color scale for fair comparison
vmax = max(
    matrix.max()
    for matrix in glcm_examples
)

for row, matrix in enumerate(glcm_examples):

    heatmap = axes[row, 2].imshow(
        matrix,
        cmap="viridis",
        vmin=0,
        vmax=vmax,
        interpolation="nearest",
        origin="upper"
    )

    axes[row, 2].set_title(
        "GLCM (d=1, angle=0)"
    )

    axes[row, 2].set_xlabel(
        "Neighbour gray level"
    )

    axes[row, 2].set_ylabel(
        "Reference gray level"
    )

    axes[row, 2].set_xticks(
        [0, 4, 8, 12, 15]
    )

    axes[row, 2].set_yticks(
        [0, 4, 8, 12, 15]
    )

    fig.colorbar(
        heatmap,
        ax=axes[row, 2],
        fraction=0.046,
        pad=0.04
    )


# ==================================================
# 5. SAVE RESULTS
# ==================================================

results_dir = ROOT / "results"

figures_dir = results_dir / "figures"

figures_dir.mkdir(
    parents=True,
    exist_ok=True
)

figure_path = (
    figures_dir
    / "glcm_features_comparison.png"
)

plt.savefig(
    figure_path,
    dpi=200,
    bbox_inches="tight"
)

feature_table = pd.DataFrame(records)

csv_path = (
    results_dir
    / "glcm_features_samples.csv"
)

feature_table.to_csv(
    csv_path,
    index=False
)

print("\n" + "=" * 60)

print("Number of sample images:", len(records))

print("Number of GLCMs per image:", 8)

print("Number of features per image:", FEATURE_COUNT)

print(
    "Sample feature matrix shape:",
    feature_table[feature_names].shape
)

print("Figure saved to:", figure_path)

print("CSV saved to:", csv_path)

plt.show()
