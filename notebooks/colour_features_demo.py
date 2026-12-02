from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.preprocessing import resize_bilinear

from src.colour_features import (
    extract_colour_features,
    get_colour_feature_names
)


# ==================================================
# 1. LOAD DATASET
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

dataset = pd.read_csv(
    ROOT / "splits" / "dataset_manifest.csv"
)

train_data = dataset[
    dataset["split"] == "TRAIN"
]

# Select three different breeds
breeds = [
    "Abyssinian",
    "Bengal",
    "beagle"
]

feature_names = get_colour_feature_names()

records = []


# ==================================================
# 2. PREPARE FIGURE
# ==================================================

fig, axes = plt.subplots(
    3, 5, figsize=(18, 10)
)

histogram_names = [
    "Red",
    "Green",
    "Blue",
    "Hue"
]

histogram_colors = [
    "red",
    "green",
    "blue",
    "purple"
]


# ==================================================
# 3. PROCESS EACH SAMPLE IMAGE
# ==================================================

for row, breed in enumerate(breeds):

    # Find an image of the selected breed
    matches = train_data[
        train_data["breed"].str.lower() == breed.lower()
    ]

    if matches.empty:
        raise ValueError(f"Breed not found: {breed}")

    sample = matches.iloc[0]

    image_path = (
        ROOT / "data" / "images" / sample["filename"]
    )

    # Read image
    image_bgr = cv2.imread(str(image_path))

    if image_bgr is None:
        raise ValueError(f"Cannot read: {image_path}")

    # Convert BGR to RGB
    image_rgb = cv2.cvtColor(
        image_bgr, cv2.COLOR_BGR2RGB
    )

    # Baseline preprocessing: resizing only
    image = resize_bilinear(
        image_rgb, 128, 128
    )

    # Extract 88 colour features
    features = extract_colour_features(image)

    assert features.shape == (88,)

    assert np.all(np.isfinite(features))

    # Print image information
    print("\n" + "=" * 50)

    print("Image:", sample["filename"])
    print("Breed:", sample["breed"])
    print("Image shape:", image.shape)
    print("Feature vector shape:", features.shape)

    # Print statistical features
    print("\n--- Colour Statistics ---")

    for name, feature in zip(
        feature_names[:24],
        features[:24]
    ):

        print(f"{name}: {feature:.4f}")

    # Store all features
    record = {
        "filename": sample["filename"],
        "breed": sample["breed"],
        "class_id": sample["class_id"]
    }

    record.update(
        dict(zip(feature_names, features))
    )

    records.append(record)

    # Display image
    axes[row, 0].imshow(image)

    axes[row, 0].set_title(sample["breed"])

    axes[row, 0].axis("off")

    # Display the four colour histograms
    for j in range(4):

        start = 24 + j * 16

        end = start + 16

        histogram = features[start:end]

        # Verify histogram normalization
        assert np.isclose(
            histogram.sum(), 1.0
        )

        axes[row, j + 1].bar(
            np.arange(16),
            histogram,
            color=histogram_colors[j]
        )

        axes[row, j + 1].set_title(
            histogram_names[j] + " Histogram"
        )

        axes[row, j + 1].set_xlabel("Bin")

        axes[row, j + 1].set_ylabel(
            "Relative frequency"
        )

        axes[row, j + 1].set_xlim(
            -0.5, 15.5
        )


# ==================================================
# 4. MATCH HISTOGRAM SCALES
# ==================================================

for col in range(1, 5):

    ymax = max(
        axes[row, col].get_ylim()[1]
        for row in range(3)
    )

    for row in range(3):

        axes[row, col].set_ylim(
            0, ymax
        )

plt.tight_layout()


# ==================================================
# 5. SAVE FIGURE
# ==================================================

results_dir = ROOT / "results"

figures_dir = results_dir / "figures"

figures_dir.mkdir(
    parents=True, exist_ok=True
)

figure_path = (
    figures_dir / "colour_features_comparison.png"
)

plt.savefig(
    figure_path,
    dpi=200,
    bbox_inches="tight"
)


# ==================================================
# 6. SAVE SAMPLE FEATURES
# ==================================================

feature_table = pd.DataFrame(records)

csv_path = (
    results_dir / "colour_features_samples.csv"
)

feature_table.to_csv(
    csv_path,
    index=False
)

print("\n" + "=" * 50)

print("Number of sample images:", len(records))

print(
    "Number of features per image:",
    len(feature_names)
)

print(
    "Sample feature matrix shape:",
    feature_table[feature_names].shape
)

print("Figure saved to:", figure_path)

print("CSV saved to:", csv_path)

plt.show()
