from pathlib import Path

import json
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.preprocessing import calculate_histogram

from src.handcrafted_pipeline import (
    PreprocessingConfig,
    preprocess_image
)


# ==================================================
# 1. PATHS
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

FIGURES_DIR = ROOT / "results" / "figures"

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==================================================
# 2. LOAD SELECTED PREPROCESSING CONFIGURATION
# ==================================================

with open(
    ROOT / "results"
    / "preprocessing_experiments"
    / "best_preprocessing.json",
    encoding="utf-8"
) as file:

    selected = json.load(file)["configuration"]


SIZE = selected["size"]

SELECTED_FILTER = selected["filter_type"]

SELECTED_CONTRAST = selected["contrast_type"]

SELECTED_NORMALIZATION = selected["normalize"]


print("Selected resolution:", SIZE)

print("Selected filter:", SELECTED_FILTER)

print("Selected contrast:", SELECTED_CONTRAST)

print("Selected normalization:", SELECTED_NORMALIZATION)


# ==================================================
# 3. LOAD THE SAME TRAIN IMAGE
# ==================================================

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

    raise ValueError(
        f"Cannot read image: {image_path}"
    )

image_rgb = cv2.cvtColor(
    image_bgr,
    cv2.COLOR_BGR2RGB
)

print("\nImage:", sample["filename"])

print("Breed:", sample["breed"])

print("Original shape:", image_rgb.shape)


# ==================================================
# 4. GENERATE PREPROCESSED IMAGE
# ==================================================

def process(
    filter_type="none",
    contrast_type="none",
    normalize=False
):

    config = PreprocessingConfig(

        size=SIZE,

        filter_type=filter_type,

        contrast_type=contrast_type,

        normalize=normalize
    )

    result = preprocess_image(
        image_rgb,
        config
    )

    assert result.shape == (SIZE, SIZE, 3)

    assert result.dtype == np.uint8

    return result


# ==================================================
# 5. DISPLAY IMAGES AND HISTOGRAMS
# ==================================================

def save_comparison(
    images,
    titles,
    figure_title,
    filename,
    channel_type="gray"
):

    n = len(images)

    fig, axes = plt.subplots(
        2,
        n,
        figsize=(4.5 * n, 8),
        constrained_layout=True
    )

    histograms = []

    for img in images:

        if channel_type == "gray":

            channel = cv2.cvtColor(
                img,
                cv2.COLOR_RGB2GRAY
            )

        elif channel_type == "value":

            hsv = cv2.cvtColor(
                img,
                cv2.COLOR_RGB2HSV
            )

            channel = hsv[:, :, 2]

        else:

            raise ValueError("Invalid channel type")

        histogram = calculate_histogram(
            channel
        )

        assert histogram.sum() == channel.size

        histogram = (
            histogram / channel.size
        )

        histograms.append(histogram)

    # Same vertical scale for fair comparison
    ymax = max(
        hist.max()
        for hist in histograms
    ) * 1.1

    for i, (img, title, hist) in enumerate(
        zip(images, titles, histograms)
    ):

        # Display image
        axes[0, i].imshow(
            img,
            interpolation="nearest"
        )

        axes[0, i].set_title(
            title,
            fontsize=12
        )

        axes[0, i].axis("off")

        # Display histogram
        axes[1, i].bar(
            np.arange(256),
            hist,
            width=1,
            color="gray"
        )

        histogram_title = (

            "Grayscale Histogram"

            if channel_type == "gray"

            else "HSV Value Histogram"
        )

        axes[1, i].set_title(
            histogram_title
        )

        axes[1, i].set_xlim(0, 255)

        axes[1, i].set_ylim(0, ymax)

        axes[1, i].set_xlabel("Intensity")

        axes[1, i].set_ylabel(
            "Relative Frequency"
        )

        axes[1, i].grid(
            alpha=0.15
        )

        print(
            title.replace("\n", " "),
            ":", img.shape
        )

    fig.suptitle(
        figure_title,
        fontsize=16,
        fontweight="bold"
    )

    output = FIGURES_DIR / filename

    fig.savefig(
        output,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print("\nFigure saved to:", output)


# ==================================================
# 6. FILTERING COMPARISON
# ==================================================

print("\n--- FILTERING COMPARISON ---")

before_filtering = process()

mean_image = process(
    filter_type="mean"
)

gaussian_image = process(
    filter_type="gaussian"
)

median_image = process(
    filter_type="median"
)

save_comparison(

    images=[
        before_filtering,
        mean_image,
        gaussian_image,
        median_image
    ],

    titles=[
        f"Before Filtering\n{SIZE} x {SIZE}",
        "Mean Filter\n3 x 3",
        "Gaussian Filter\n3 x 3, Sigma = 1",
        "Median Filter\n3 x 3"
    ],

    figure_title=(
        f"Filtering Comparison - {SIZE} x {SIZE}"
    ),

    filename=f"all_filters_comparison_{SIZE}.png",

    channel_type="gray"
)


# ==================================================
# 7. CONTRAST COMPARISON
# ==================================================

print("\n--- CONTRAST COMPARISON ---")

before_contrast = process(
    filter_type=SELECTED_FILTER
)

stretched_image = process(
    filter_type=SELECTED_FILTER,
    contrast_type="stretch"
)

equalized_image = process(
    filter_type=SELECTED_FILTER,
    contrast_type="equalization"
)

save_comparison(

    images=[
        before_contrast,
        stretched_image,
        equalized_image
    ],

    titles=[
        "Before Contrast\nAfter Gaussian Filtering",
        "Contrast Stretching",
        "Histogram Equalization"
    ],

    figure_title=(
        f"Contrast Enhancement Comparison - "
        f"{SIZE} x {SIZE}"
    ),

    filename=f"contrast_methods_comparison_{SIZE}.png",

    channel_type="value"
)


# ==================================================
# 8. NORMALIZATION COMPARISON
# ==================================================

print("\n--- NORMALIZATION COMPARISON ---")

before_normalization = process(

    filter_type=SELECTED_FILTER,

    contrast_type=SELECTED_CONTRAST
)

normalized_image = process(

    filter_type=SELECTED_FILTER,

    contrast_type=SELECTED_CONTRAST,

    normalize=True
)

save_comparison(

    images=[
        before_normalization,
        normalized_image
    ],

    titles=[
        "Before Normalization\nAfter Gaussian Filtering",
        "After Normalization\nTarget Mean = 128, STD = 50"
    ],

    figure_title=(
        f"Intensity Normalization Comparison - "
        f"{SIZE} x {SIZE}"
    ),

    filename=(
        f"intensity_normalization_comparison_{SIZE}.png"
    ),

    channel_type="value"
)


# ==================================================
# 9. FINAL SELECTED PREPROCESSING PIPELINE
# ==================================================

print("\n--- FINAL SELECTED PIPELINE ---")

resized_image = process()

final_image = process(

    filter_type=SELECTED_FILTER,

    contrast_type=SELECTED_CONTRAST,

    normalize=SELECTED_NORMALIZATION
)

save_comparison(

    images=[
        image_rgb,
        resized_image,
        final_image
    ],

    titles=[
        "Original Image",
        f"Bilinear Resizing\n{SIZE} x {SIZE}",
        "Final Preprocessed Image\nGaussian Filter"
    ],

    figure_title="Final Selected Preprocessing Pipeline",

    filename="final_preprocessing_pipeline.png",

    channel_type="gray"
)


# ==================================================
# 10. FINAL VERIFICATION
# ==================================================

np.testing.assert_array_equal(
    final_image,
    gaussian_image
)

print("\n" + "=" * 60)

print("FINAL PREPROCESSING FIGURES COMPLETED")

print("Resolution:", SIZE)

print("Selected filter:", SELECTED_FILTER)

print("Selected contrast:", SELECTED_CONTRAST)

print("Selected normalization:", SELECTED_NORMALIZATION)

print("Final image verification: PASSED")

print("Figures saved to:", FIGURES_DIR)

print("New classification experiments: 0")

print("=" * 60)
