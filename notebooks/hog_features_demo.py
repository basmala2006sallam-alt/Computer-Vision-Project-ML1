from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.collections import LineCollection

from src.preprocessing import resize_bilinear

from src.hog_features import (
    compute_hog,
    pool_hog_blocks,
    get_hog_feature_names,
    get_pooled_hog_feature_names
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

IMAGE_SIZE = 128

CELL_SIZE = 8

BLOCK_SIZE = 2

BINS = 9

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

hog_names = get_hog_feature_names(
    (IMAGE_SIZE, IMAGE_SIZE),
    CELL_SIZE,
    BLOCK_SIZE,
    BINS
)

pooled_names = get_pooled_hog_feature_names(
    BLOCK_SIZE,
    BINS
)

hog_records = []

pooled_records = []

pooled_examples = []


# ==================================================
# 2. HOG VISUALIZATION FUNCTION
# ==================================================

def display_hog(
    ax,
    cell_histograms,
    cell_size=8
):

    cells_y, cells_x, bins = (
        cell_histograms.shape
    )

    height = cells_y * cell_size

    width = cells_x * cell_size

    maximum = cell_histograms.max()

    # Black background
    ax.imshow(
        np.zeros((height, width)),
        cmap="gray",
        vmin=0,
        vmax=1
    )

    segments = []

    strengths = []

    if maximum > 0:

        for row in range(cells_y):

            for col in range(cells_x):

                # Center of each cell
                cy = row * cell_size + cell_size / 2

                cx = col * cell_size + cell_size / 2

                histogram = cell_histograms[row, col]

                for b in range(bins):

                    strength = histogram[b] / maximum

                    if strength <= 0:
                        continue

                    angle = (
                        np.pi * b / bins
                    )

                    half_length = (
                        cell_size
                        * 0.45
                        * strength
                    )

                    dx = half_length * np.cos(angle)

                    dy = half_length * np.sin(angle)

                    segments.append([
                        (cx - dx, cy - dy),
                        (cx + dx, cy + dy)
                    ])

                    strengths.append(strength)

    if segments:

        line_collection = LineCollection(
            segments,
            cmap="gray",
            linewidths=1.0
        )

        line_collection.set_array(
            np.asarray(strengths)
        )

        line_collection.set_clim(0, 1)

        ax.add_collection(line_collection)

    ax.set_xlim(0, width)

    ax.set_ylim(height, 0)

    ax.set_aspect("equal")

    ax.axis("off")


# ==================================================
# 3. PREPARE FIGURE
# ==================================================

fig, axes = plt.subplots(
    3, 4,
    figsize=(16, 11),
    constrained_layout=True
)


# ==================================================
# 4. PROCESS SAMPLE IMAGES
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

    # Read image
    image_bgr = cv2.imread(str(image_path))

    if image_bgr is None:
        raise ValueError(
            f"Cannot read: {image_path}"
        )

    image_rgb = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2RGB
    )

    # Baseline preprocessing: resize only
    image = resize_bilinear(
        image_rgb,
        IMAGE_SIZE,
        IMAGE_SIZE
    )

    # Calculate all HOG intermediate results
    magnitude, orientation, cell_histograms, blocks = (
        compute_hog(
            image,
            CELL_SIZE,
            BLOCK_SIZE,
            BINS
        )
    )

    # Full HOG descriptor
    hog_features = blocks.ravel().astype(
        np.float32
    )

    # Pooled HOG descriptor
    pooled_features = pool_hog_blocks(blocks)

    # Verify dimensions
    assert hog_features.shape == (8100,)

    assert pooled_features.shape == (36,)

    assert np.all(np.isfinite(hog_features))

    assert np.all(np.isfinite(pooled_features))

    pooled_matrix = pooled_features.reshape(
        BLOCK_SIZE ** 2,
        BINS
    )

    pooled_examples.append(pooled_matrix)

    # ------------------------------------------
    # Print information
    # ------------------------------------------

    print("\n" + "=" * 60)

    print("Image:", sample["filename"])

    print("Breed:", sample["breed"])

    print("Image shape:", image.shape)

    print("Gradient magnitude shape:", magnitude.shape)

    print("Gradient orientation shape:", orientation.shape)

    print("Cell histograms shape:", cell_histograms.shape)

    print("Normalized blocks shape:", blocks.shape)

    print("HOG feature vector shape:", hog_features.shape)

    print("Pooled HOG shape:", pooled_features.shape)

    print(
        "Pooled HOG values:",
        np.round(pooled_features, 4)
    )

    # ------------------------------------------
    # Save feature records
    # ------------------------------------------

    metadata = {
        "filename": sample["filename"],
        "breed": sample["breed"],
        "class_id": sample["class_id"]
    }

    hog_record = metadata.copy()

    hog_record.update(
        dict(zip(hog_names, hog_features))
    )

    hog_records.append(hog_record)

    pooled_record = metadata.copy()

    pooled_record.update(
        dict(zip(pooled_names, pooled_features))
    )

    pooled_records.append(pooled_record)

    # ------------------------------------------
    # Column 1: Original image
    # ------------------------------------------

    axes[row, 0].imshow(image)

    axes[row, 0].set_title(sample["breed"])

    axes[row, 0].axis("off")

    # ------------------------------------------
    # Column 2: Gradient magnitude
    # ------------------------------------------

    axes[row, 1].imshow(
        magnitude,
        cmap="gray"
    )

    axes[row, 1].set_title(
        "Gradient Magnitude"
    )

    axes[row, 1].axis("off")

    # ------------------------------------------
    # Column 3: HOG visualization
    # ------------------------------------------

    display_hog(
        axes[row, 2],
        cell_histograms,
        CELL_SIZE
    )

    axes[row, 2].set_title(
        "HOG Orientation Histograms"
    )


# ==================================================
# 5. POOLED HOG VISUALIZATION
# ==================================================

# Same scale for all pooled heatmaps
vmax = max(
    float(matrix.max())
    for matrix in pooled_examples
)

if vmax == 0:

    vmax = 1.0

for row, matrix in enumerate(pooled_examples):

    heatmap = axes[row, 3].imshow(
        matrix,
        cmap="viridis",
        aspect="auto",
        vmin=0,
        vmax=vmax
    )

    axes[row, 3].set_title(
        "Pooled HOG (4 x 9)"
    )

    axes[row, 3].set_xlabel(
        "Gradient orientation (degrees)"
    )

    axes[row, 3].set_ylabel(
        "Relative cell position in block"
    )

    axes[row, 3].set_xticks(
        np.arange(BINS)
    )

    axes[row, 3].set_xticklabels(
        np.arange(BINS) * 20
    )

    axes[row, 3].set_yticks(
        np.arange(4)
    )

    axes[row, 3].set_yticklabels([
        "Top-left",
        "Top-right",
        "Bottom-left",
        "Bottom-right"
    ])

    fig.colorbar(
        heatmap,
        ax=axes[row, 3],
        fraction=0.046,
        pad=0.04
    )


# ==================================================
# 6. SAVE RESULTS
# ==================================================

results_dir = ROOT / "results"

figures_dir = results_dir / "figures"

figures_dir.mkdir(
    parents=True,
    exist_ok=True
)

figure_path = (
    figures_dir / "hog_features_comparison.png"
)

plt.savefig(
    figure_path,
    dpi=200,
    bbox_inches="tight"
)

# Save full HOG features
hog_table = pd.DataFrame(hog_records)

hog_table.to_csv(
    results_dir / "hog_features_samples.csv",
    index=False
)

# Save pooled HOG features
pooled_table = pd.DataFrame(pooled_records)

pooled_table.to_csv(
    results_dir / "pooled_hog_features_samples.csv",
    index=False
)

print("\n" + "=" * 60)

print("Number of sample images:", len(hog_records))

print(
    "HOG features per image:",
    len(hog_names)
)

print(
    "Pooled HOG features per image:",
    len(pooled_names)
)

print(
    "HOG sample matrix shape:",
    hog_table[hog_names].shape
)

print(
    "Pooled HOG sample matrix shape:",
    pooled_table[pooled_names].shape
)

print("Figure saved to:", figure_path)

print("=" * 60)

plt.show()
