from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.preprocessing import (
    resize_bilinear,
    contrast_stretching,
    histogram_equalization,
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
# 2. RESIZE AND APPLY CONTRAST METHODS
# ==================================================

original = resize_bilinear(image_rgb, 128, 128)

# Apply each method independently
stretched = contrast_stretching(original)

equalized = histogram_equalization(original)


# ==================================================
# 3. PREPARE COMPARISON
# ==================================================

images = [
    original,
    stretched,
    equalized
]

titles = [
    "Before Enhancement",
    "Contrast Stretching",
    "Histogram Equalization"
]

fig, axes = plt.subplots(
    2, 3, figsize=(15, 8)
)

print("Image:", sample["filename"])
print("Breed:", sample["breed"])

print("\n--- Contrast Enhancement Results ---")


# ==================================================
# 4. DISPLAY IMAGES AND HISTOGRAMS
# ==================================================

for i, (img, title) in enumerate(zip(images, titles)):

    # Verify dimensions
    assert img.shape == original.shape
    assert img.dtype == np.uint8

    # Convert image to HSV
    hsv = cv2.cvtColor(
        img, cv2.COLOR_RGB2HSV
    )

    value = hsv[:, :, 2]

    # Print intensity information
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

    # Calculate Value channel histogram
    hist = calculate_histogram(value)

    assert hist.sum() == value.size

    # Normalize histogram counts
    hist = hist / value.size

    # Plot histogram
    axes[1, i].plot(hist, color="gray")

    axes[1, i].set_title("Value Channel Histogram")
    axes[1, i].set_xlim(0, 255)
    axes[1, i].set_xlabel("Intensity")
    axes[1, i].set_ylabel("Relative frequency")

# Keep the same histogram scale
ymax = max(ax.get_ylim()[1] for ax in axes[1])

for ax in axes[1]:
    ax.set_ylim(0, ymax)

plt.tight_layout()


# ==================================================
# 5. SAVE FIGURE
# ==================================================

figures_dir = ROOT / "results" / "figures"

figures_dir.mkdir(
    parents=True,
    exist_ok=True
)

output_path = (
    figures_dir / "contrast_methods_comparison.png"
)

plt.savefig(
    output_path,
    dpi=200,
    bbox_inches="tight"
)

print("\nAll image dimensions are correct!")
print("Figure saved to:", output_path)

plt.show()
