from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.preprocessing import (
    resize_bilinear,
    intensity_normalization,
    calculate_histogram
)


# ==================================================
# 1. LOAD TRAINING IMAGE
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

dataset = pd.read_csv(
    ROOT / "splits" / "dataset_manifest.csv"
)

sample = dataset[
    dataset["split"] == "TRAIN"
].iloc[0]

image_path = (
    ROOT / "data" / "images" / sample["filename"]
)

image_bgr = cv2.imread(str(image_path))

if image_bgr is None:
    raise ValueError(f"Cannot read image: {image_path}")

image_rgb = cv2.cvtColor(
    image_bgr, cv2.COLOR_BGR2RGB
)


# ==================================================
# 2. RESIZE AND INTENSITY NORMALIZATION
# ==================================================

original = resize_bilinear(
    image_rgb, 128, 128
)

normalized = intensity_normalization(
    original,
    target_mean=128,
    target_std=50
)


# ==================================================
# 3. PREPARE COMPARISON
# ==================================================

images = [
    original,
    normalized
]

titles = [
    "Before Normalization",
    "After Intensity Normalization"
]

fig, axes = plt.subplots(
    2, 2, figsize=(12, 8)
)

print("Image:", sample["filename"])
print("Breed:", sample["breed"])

print("\n--- Intensity Normalization Results ---")


# ==================================================
# 4. DISPLAY IMAGES AND HISTOGRAMS
# ==================================================

for i, (img, title) in enumerate(zip(images, titles)):

    # Verify image properties
    assert img.shape == original.shape
    assert img.dtype == np.uint8

    # Convert to HSV
    hsv = cv2.cvtColor(
        img, cv2.COLOR_RGB2HSV
    )

    value = hsv[:, :, 2]

    # Print image statistics
    print("\n" + title)

    print("Shape:", img.shape)
    print("Minimum V:", value.min())
    print("Maximum V:", value.max())
    print("Mean V:", round(value.mean(), 2))
    print("Standard deviation V:", round(value.std(), 2))

    # Display RGB image
    axes[0, i].imshow(
        img, interpolation="nearest"
    )

    axes[0, i].set_title(title)
    axes[0, i].axis("off")

    # Calculate histogram
    hist = calculate_histogram(value)

    assert hist.sum() == value.size

    # Normalize histogram counts
    hist = hist / value.size

    # Display histogram
    axes[1, i].plot(
        hist, color="gray"
    )

    axes[1, i].set_title(
        "Value Channel Histogram"
    )

    axes[1, i].set_xlim(0, 255)
    axes[1, i].set_xlabel("Intensity")
    axes[1, i].set_ylabel("Relative frequency")


# ==================================================
# 5. USE THE SAME HISTOGRAM SCALE
# ==================================================

ymax = max(
    ax.get_ylim()[1] for ax in axes[1]
)

for ax in axes[1]:
    ax.set_ylim(0, ymax)

plt.tight_layout()


# ==================================================
# 6. SAVE FIGURE
# ==================================================

figures_dir = ROOT / "results" / "figures"

figures_dir.mkdir(
    parents=True,
    exist_ok=True
)

output_path = (
    figures_dir / "intensity_normalization_comparison.png"
)

plt.savefig(
    output_path,
    dpi=200,
    bbox_inches="tight"
)

print("\nAll image dimensions are correct!")
print("Figure saved to:", output_path)

plt.show()
