from pathlib import Path
import cv2
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from src.preprocessing import resize_bilinear

ROOT = Path(__file__).resolve().parent.parent

# Load saved dataset
dataset = pd.read_csv(
    ROOT / "splits" / "dataset_manifest.csv"
)

# Select a training image
sample = dataset[dataset["split"] == "TRAIN"].iloc[0]

image_path = ROOT / "data" / "images" / sample["filename"]

image_bgr = cv2.imread(str(image_path))

if image_bgr is None:
    raise ValueError(f"Cannot read image: {image_path}")

image_rgb = cv2.cvtColor(
    image_bgr, cv2.COLOR_BGR2RGB
)

# Resize the original image independently
image_128 = resize_bilinear(image_rgb, 128, 128)
image_96 = resize_bilinear(image_rgb, 96, 96)
image_64 = resize_bilinear(image_rgb, 64, 64)

print("Original shape:", image_rgb.shape)
print("128 shape:", image_128.shape)
print("96 shape:", image_96.shape)
print("64 shape:", image_64.shape)

# Prepare images for comparison
images = [image_rgb, image_128, image_96, image_64]

titles = [
    "Original",
    "128 x 128",
    "96 x 96",
    "64 x 64"
]

fig, axes = plt.subplots(2, 4, figsize=(16, 8))

for i, (img, title) in enumerate(zip(images, titles)):

    # Display image
    axes[0, i].imshow(img, interpolation="nearest")
    axes[0, i].set_title(title)
    axes[0, i].axis("off")

    # Calculate grayscale histogram
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    hist = np.bincount(
        gray.ravel(), minlength=256
    )

    # Normalize histogram for fair comparison
    hist = hist / gray.size

    axes[1, i].plot(hist, color="gray")
    axes[1, i].set_title("Histogram")
    axes[1, i].set_xlim(0, 255)
    axes[1, i].set_xlabel("Intensity")
    axes[1, i].set_ylabel("Relative frequency")

plt.tight_layout()

# Save the figure for the report
figures_dir = ROOT / "results" / "figures"
figures_dir.mkdir(parents=True, exist_ok=True)

plt.savefig(
    figures_dir / "resizing_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
