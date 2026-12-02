import numpy as np
import cv2


# ==================================================
# 1. COLOUR STATISTICS
# ==================================================

def calculate_statistics(channel):

    values = channel.astype(np.float64).ravel()

    if values.size == 0:
        raise ValueError("Empty channel")

    # Calculate mean
    mean = np.mean(values)

    # Calculate standard deviation
    centered = values - mean

    std = np.sqrt(np.mean(centered ** 2))

    # Handle constant-intensity channels
    if std == 0:

        skewness = 0.0
        kurtosis = 0.0

    else:

        z = centered / std

        # Calculate skewness
        skewness = np.mean(z ** 3)

        # Calculate Pearson kurtosis
        kurtosis = np.mean(z ** 4)

    return np.array([
        mean,
        std,
        skewness,
        kurtosis
    ], dtype=np.float64)


# ==================================================
# 2. COLOUR HISTOGRAM
# ==================================================

def colour_histogram(
    channel,
    bins=16,
    value_range=256
):

    if bins <= 0 or value_range <= 0:
        raise ValueError("Invalid histogram settings")

    values = channel.astype(np.int32).ravel()

    if values.size == 0:
        raise ValueError("Empty channel")

    if np.any(values < 0) or np.any(values >= value_range):
        raise ValueError("Pixel value outside histogram range")

    # Determine the bin of each pixel
    bin_indices = (values * bins) // value_range

    # Initialize histogram
    histogram = np.zeros(
        bins, dtype=np.float64
    )

    # Count pixels in each bin
    np.add.at(histogram, bin_indices, 1)

    # Normalize histogram
    return histogram / values.size


# ==================================================
# 3. EXTRACT ALL COLOUR FEATURES
# ==================================================

def extract_colour_features(image, bins=16):

    # Validate input image
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an RGB image")

    if image.dtype != np.uint8 or image.size == 0:
        raise ValueError("Expected a non-empty uint8 image")

    # Convert RGB to HSV
    hsv = cv2.cvtColor(
        image, cv2.COLOR_RGB2HSV
    )

    # Extract RGB channels
    red, green, blue = [
        image[:, :, i] for i in range(3)
    ]

    # Extract HSV channels
    hue, saturation, value = [
        hsv[:, :, i] for i in range(3)
    ]

    # Extract 24 statistical features
    statistics = []

    for channel in [
        red, green, blue,
        hue, saturation, value
    ]:

        statistics.extend(
            calculate_statistics(channel)
        )

    # Extract RGB histograms
    hist_red = colour_histogram(red, bins, 256)

    hist_green = colour_histogram(green, bins, 256)

    hist_blue = colour_histogram(blue, bins, 256)

    # Extract hue histogram
    hist_hue = colour_histogram(hue, bins, 180)

    # Combine all features
    features = np.concatenate([
        np.array(statistics),
        hist_red,
        hist_green,
        hist_blue,
        hist_hue
    ])

    return features.astype(np.float32)


# ==================================================
# 4. FEATURE NAMES
# ==================================================

def get_colour_feature_names(bins=16):

    names = []

    # Statistical feature names
    for channel in ["R", "G", "B", "H", "S", "V"]:

        for statistic in [
            "mean",
            "std",
            "skewness",
            "kurtosis"
        ]:

            names.append(
                f"colour_{channel}_{statistic}"
            )

    # Histogram feature names
    for channel in ["R", "G", "B", "H"]:

        for i in range(bins):

            names.append(
                f"colour_{channel}_hist_bin_{i:02d}"
            )

    return names
