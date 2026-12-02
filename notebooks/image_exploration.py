from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Project paths
ROOT = Path(__file__).resolve().parent.parent

IMAGES_DIR = ROOT / "data" / "images"
SPLITS_DIR = ROOT / "splits"

# Load the saved dataset
dataset = pd.read_csv(
    SPLITS_DIR / "dataset_manifest.csv"
)

# Select only TRAIN images
train_data = dataset[dataset["split"] == "TRAIN"]

# Select the first training image
sample = train_data.iloc[0]

image_path = IMAGES_DIR / sample["filename"]

# Read the image
image_bgr = cv2.imread(str(image_path))

if image_bgr is None:
    raise ValueError(f"Cannot read image: {image_path}")

# Convert BGR to RGB
image_rgb = cv2.cvtColor(
    image_bgr, cv2.COLOR_BGR2RGB
)

# Display image information
print("Image name:", sample["filename"])
print("Breed:", sample["breed"])
print("Class ID:", sample["class_id"])
print("Split:", sample["split"])

# Image properties
height, width, channels = image_rgb.shape

print("\n--- Image Properties ---")

print("Image shape:", image_rgb.shape)
print("Height:", height)
print("Width:", width)
print("Number of channels:", channels)

print("Number of pixels:", height * width)
print("Total values:", image_rgb.size)

print("Data type:", image_rgb.dtype)
print("Minimum intensity:", image_rgb.min())
print("Maximum intensity:", image_rgb.max())

# Inspect one pixel
print("\nFirst pixel RGB:", image_rgb[0, 0])


# Separate RGB channels
red = image_rgb[:, :, 0]
green = image_rgb[:, :, 1]
blue = image_rgb[:, :, 2]

# Print channel information
print("\n--- RGB Channels ---")
print("Red shape:", red.shape)
print("Green shape:", green.shape)
print("Blue shape:", blue.shape)

print("Mean Red:", red.mean())
print("Mean Green:", green.mean())
print("Mean Blue:", blue.mean())

# Display original image and channels
fig, axes = plt.subplots(1, 4, figsize=(14, 5))

axes[0].imshow(image_rgb)
axes[0].set_title("Original RGB")

axes[1].imshow(red, cmap="gray", vmin=0, vmax=255)
axes[1].set_title("Red Channel")

axes[2].imshow(green, cmap="gray", vmin=0, vmax=255)
axes[2].set_title("Green Channel")

axes[3].imshow(blue, cmap="gray", vmin=0, vmax=255)
axes[3].set_title("Blue Channel")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()

# Convert RGB image to grayscale
image_gray = cv2.cvtColor(
    image_rgb, cv2.COLOR_RGB2GRAY
)

# Convert RGB image to HSV
image_hsv = cv2.cvtColor(
    image_rgb, cv2.COLOR_RGB2HSV
)

# Separate HSV channels
hue = image_hsv[:, :, 0]
saturation = image_hsv[:, :, 1]
value = image_hsv[:, :, 2]

# Print information
print("\n--- Colour Spaces ---")
print("RGB shape:", image_rgb.shape)
print("Grayscale shape:", image_gray.shape)
print("HSV shape:", image_hsv.shape)

print("First pixel RGB:", image_rgb[0, 0])
print("First pixel HSV:", image_hsv[0, 0])
print("First pixel Gray:", image_gray[0, 0])

# Display different representations
fig, axes = plt.subplots(1, 5, figsize=(16, 5))

axes[0].imshow(image_rgb)
axes[0].set_title("Original RGB")

axes[1].imshow(image_gray, cmap="gray", vmin=0, vmax=255)
axes[1].set_title("Grayscale")

axes[2].imshow(hue, cmap="hsv", vmin=0, vmax=179)
axes[2].set_title("Hue")

axes[3].imshow(saturation, cmap="gray", vmin=0, vmax=255)
axes[3].set_title("Saturation")

axes[4].imshow(value, cmap="gray", vmin=0, vmax=255)
axes[4].set_title("Value")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()

# Calculate histogram from scratch
def calculate_histogram(channel):

    histogram = np.zeros(256, dtype=np.int64)

    for pixel in channel.ravel():
        histogram[int(pixel)] += 1

    return histogram


# Calculate RGB histograms
hist_red = calculate_histogram(red)
hist_green = calculate_histogram(green)
hist_blue = calculate_histogram(blue)

# Calculate grayscale histogram
hist_gray = calculate_histogram(image_gray)

# Verify histogram counts
print("\n--- Histogram Verification ---")

print("Total pixels:", height * width)
print("Red histogram sum:", hist_red.sum())
print("Green histogram sum:", hist_green.sum())
print("Blue histogram sum:", hist_blue.sum())
print("Grayscale histogram sum:", hist_gray.sum())

assert hist_red.sum() == height * width
assert hist_green.sum() == height * width
assert hist_blue.sum() == height * width
assert hist_gray.sum() == height * width

print("All histogram checks passed!")

# Display histograms
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

axes[0, 0].plot(hist_red, color="red")
axes[0, 0].set_title("Red Histogram")

axes[0, 1].plot(hist_green, color="green")
axes[0, 1].set_title("Green Histogram")

axes[1, 0].plot(hist_blue, color="blue")
axes[1, 0].set_title("Blue Histogram")

axes[1, 1].plot(hist_gray, color="gray")
axes[1, 1].set_title("Grayscale Histogram")

for ax in axes.ravel():
    ax.set_xlabel("Pixel Intensity")
    ax.set_ylabel("Frequency")
    ax.set_xlim(0, 255)
    ax.grid(alpha=0.2)

plt.tight_layout()
plt.show()
