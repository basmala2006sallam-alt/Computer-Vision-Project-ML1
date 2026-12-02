from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.preprocessing import (
    resize_bilinear,
    mean_filter,
    gaussian_filter,
    median_filter
)


# ==================================================
# 1. LOAD IMAGE
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

dataset = pd.read_csv(
    ROOT / "splits" / "dataset_manifest.csv"
)

sample = dataset[dataset["split"] == "TRAIN"].iloc[0]

image_path = ROOT / "data" / "images" / sample["filename"]

image_bgr = cv2.imread(str(image_path))

if image_bgr is None:
    raise ValueError(f"Cannot read image: {image_path}")

image_rgb = cv2.cvtColor(
    image_bgr, cv2.COLOR_BGR2RGB
)


# ==================================================
# 2. RESIZE AND APPLY FILTERS
# ==================================================

# Fixed resolution for visualization
original = resize_bilinear(image_rgb, 128, 128)

# Apply each filter independently
mean_image = mean_filter(original, 3)

gaussian_image = gaussian_filter(original, 3, 1.0)

median_image = median_filter(original, 3)


# ==================================================
# 3. VERIFY IMAGE DIMENSIONS
# ==================================================

print("Image:", sample["filename"])
print("Breed:", sample["breed"])

print("\n--- Filtering Results ---")

print("Original shape:", original.shape)
print("Mean shape:", mean_image.shape)
print("Gaussian shape:", gaussian_image.shape)
print("Median shape:", median_image.shape)

assert mean_image.shape == original.shape
assert gaussian_image.shape == original.shape
assert median_image.shape == original.shape

print("All image dimensions are correct!")


# ==================================================
# 4. PREPARE COMPARISON
# ==================================================

images = [
    original,
    mean_image,
    gaussian_image,
    median_image
]

titles = [
    "Before Filtering",
    "Mean Filter 3 x 3",
    "Gaussian Filter 3 x 3",
    "Median Filter 3 x 3"
]

fig, axes = plt.subplots(2, 4, figsize=(16, 8))


# ==================================================
# 5. DISPLAY IMAGES AND HISTOGRAMS
# ==================================================

for i, (img, title) in enumerate(zip(images, titles)):

    # Display image
    axes[0, i].imshow(img, interpolation="nearest")
    axes[0, i].set_title(title)
    axes[0, i].axis("off")

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # Calculate normalized histogram
    hist = np.bincount(
        gray.ravel(), minlength=256
    ) / gray.size

    # Display histogram
    axes[1, i].plot(hist, color="gray")
    axes[1, i].set_title("Histogram")
    axes[1, i].set_xlim(0, 255)
    axes[1, i].set_xlabel("Intensity")
    axes[1, i].set_ylabel("Relative frequency")

# Use the same histogram scale
ymax = max(ax.get_ylim()[1] for ax in axes[1])

for ax in axes[1]:
    ax.set_ylim(0, ymax)

plt.tight_layout()


# ==================================================
# 6. SAVE RESULTS
# ==================================================

figures_dir = ROOT / "results" / "figures"

figures_dir.mkdir(
    parents=True,
    exist_ok=True
)

output_path = figures_dir / "all_filters_comparison.png"

plt.savefig(
    output_path,
    dpi=200,
    bbox_inches="tight"
)

print("\nFigure saved to:", output_path)

plt.show()
