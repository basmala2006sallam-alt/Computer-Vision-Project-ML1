from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.preprocessing import resize_bilinear

from src.lbp_features import (
    calculate_lbp_map,
    extract_lbp_features,
    get_lbp_feature_names
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

IMAGE_SIZE = 128

RADIUS = 1

NEIGHBOURS = 8

GRID_SIZE = 4

BINS = NEIGHBOURS + 2

FEATURE_COUNT = BINS * (1 + GRID_SIZE ** 2)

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

feature_names = get_lbp_feature_names(
    NEIGHBOURS,
    GRID_SIZE
)

records = []


# ==================================================
# 2. PREPARE FIGURE
# ==================================================

fig, axes = plt.subplots(
    3, 4,
    figsize=(17, 11)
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
        raise ValueError(f"Breed not found: {breed}")

    sample = matches.iloc[0]

    image_path = (
        ROOT / "data" / "images"
        / sample["filename"]
    )

    image_bgr = cv2.imread(str(image_path))

    if image_bgr is None:
        raise ValueError(f"Cannot read: {image_path}")

    image_rgb = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2RGB
    )

    # Baseline: resizing only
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

    # Calculate LBP map for visualization
    lbp_map = calculate_lbp_map(
        gray,
        RADIUS,
        NEIGHBOURS
    )

    # Extract complete descriptor
    features = extract_lbp_features(
        image,
        RADIUS,
        NEIGHBOURS,
        GRID_SIZE
    )

    # Verify feature vector
    assert features.shape == (FEATURE_COUNT,)

    assert np.all(np.isfinite(features))

    histograms = features.reshape(
        1 + GRID_SIZE ** 2,
        BINS
    )

    assert np.allclose(
        histograms.sum(axis=1),
        1.0
    )

    # Separate global and grid histograms
    global_histogram = histograms[0]

    grid_histograms = histograms[1:]

    # Print information
    print("\n" + "=" * 50)

    print("Image:", sample["filename"])
    print("Breed:", sample["breed"])
    print("Image shape:", image.shape)
    print("Grayscale shape:", gray.shape)
    print("LBP map shape:", lbp_map.shape)
    print("Global histogram shape:", global_histogram.shape)
    print("Grid histograms shape:", grid_histograms.shape)
    print("Feature vector shape:", features.shape)

    print(
        "Global histogram:",
        np.round(global_histogram, 4)
    )

    print(
        "Most frequent LBP code:",
        np.argmax(global_histogram)
    )

    # Save feature record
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
    # Display original RGB image
    # ------------------------------------------

    axes[row, 0].imshow(image)

    axes[row, 0].set_title(sample["breed"])

    axes[row, 0].axis("off")

    # ------------------------------------------
    # Display LBP map
    # ------------------------------------------

    axes[row, 1].imshow(
        lbp_map,
        cmap="tab10",
        vmin=-0.5,
        vmax=BINS - 0.5,
        interpolation="nearest"
    )

    axes[row, 1].set_title("Uniform LBP Map")

    axes[row, 1].axis("off")

    # ------------------------------------------
    # Display full-image histogram
    # ------------------------------------------

    axes[row, 2].bar(
        np.arange(BINS),
        global_histogram,
        color="steelblue"
    )

    axes[row, 2].set_title(
        "Global LBP Histogram"
    )

    axes[row, 2].set_xlabel("LBP code")

    axes[row, 2].set_ylabel(
        "Relative frequency"
    )

    axes[row, 2].set_xticks(
        np.arange(BINS)
    )

    # ------------------------------------------
    # Display grid histograms as a heatmap
    # ------------------------------------------

    heatmap = axes[row, 3].imshow(
        grid_histograms,
        cmap="viridis",
        aspect="auto",
        vmin=0,
        vmax=1
    )

    axes[row, 3].set_title(
        "Grid LBP Histograms"
    )

    axes[row, 3].set_xlabel("LBP code")

    axes[row, 3].set_ylabel("Grid cell")

    axes[row, 3].set_xticks(
        np.arange(BINS)
    )

    axes[row, 3].set_yticks(
        np.arange(GRID_SIZE ** 2)
    )

    axes[row, 3].set_yticklabels(
        np.arange(1, GRID_SIZE ** 2 + 1)
    )

    fig.colorbar(
        heatmap,
        ax=axes[row, 3],
        fraction=0.046,
        pad=0.04
    )


# ==================================================
# 4. MATCH HISTOGRAM SCALES
# ==================================================

ymax = max(
    axes[row, 2].get_ylim()[1]
    for row in range(3)
)

for row in range(3):

    axes[row, 2].set_ylim(0, ymax)

plt.tight_layout()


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
    figures_dir / "lbp_features_comparison.png"
)

plt.savefig(
    figure_path,
    dpi=200,
    bbox_inches="tight"
)

feature_table = pd.DataFrame(records)

csv_path = (
    results_dir / "lbp_features_samples.csv"
)

feature_table.to_csv(
    csv_path,
    index=False
)

print("\n" + "=" * 50)

print("Number of sample images:", len(records))

print("Number of features per image:", FEATURE_COUNT)

print(
    "Sample feature matrix shape:",
    feature_table[feature_names].shape
)

print("Figure saved to:", figure_path)

print("CSV saved to:", csv_path)

plt.show()
