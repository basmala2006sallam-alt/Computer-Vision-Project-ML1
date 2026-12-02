import numpy as np
import cv2


# ==================================================
# 1. GRAY-LEVEL QUANTIZATION
# ==================================================

def quantize_gray(gray, levels=16):

    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("Expected uint8 grayscale image")

    if gray.size == 0:
        raise ValueError("Empty image")

    if not isinstance(levels, (int, np.integer)):
        raise ValueError("Levels must be an integer")

    if not 2 <= levels <= 256:
        raise ValueError("Levels must be between 2 and 256")

    quantized = (
        gray.astype(np.int32) * levels
    ) // 256

    return quantized


# ==================================================
# 2. CALCULATE DIRECTION OFFSET
# ==================================================

def get_glcm_offset(distance, angle):

    if not isinstance(distance, (int, np.integer)):
        raise ValueError("Distance must be an integer")

    if distance < 1:
        raise ValueError("Distance must be positive")

    offsets = {
        0:   (0, 1),
        45:  (-1, 1),
        90:  (-1, 0),
        135: (-1, -1)
    }

    if angle not in offsets:
        raise ValueError("Unsupported angle")

    dy, dx = offsets[angle]

    return dy * distance, dx * distance


# ==================================================
# 3. BUILD GLCM MATRIX
# ==================================================

def calculate_glcm(
    quantized,
    levels=16,
    distance=1,
    angle=0,
    symmetric=True
):

    if quantized.ndim != 2:
        raise ValueError("Expected a 2D quantized image")

    if not np.issubdtype(quantized.dtype, np.integer):
        raise ValueError("Expected integer gray levels")

    if np.any(quantized < 0) or np.any(quantized >= levels):
        raise ValueError("Invalid gray levels")

    height, width = quantized.shape

    dy, dx = get_glcm_offset(
        distance,
        angle
    )

    if abs(dy) >= height or abs(dx) >= width:
        raise ValueError("Distance too large for image")

    # Determine valid reference coordinates
    y_start = max(0, -dy)
    y_end = min(height, height - dy)

    x_start = max(0, -dx)
    x_end = min(width, width - dx)

    # Reference pixels
    reference = quantized[
        y_start:y_end,
        x_start:x_end
    ]

    # Corresponding neighbour pixels
    neighbour = quantized[
        y_start + dy:y_end + dy,
        x_start + dx:x_end + dx
    ]

    # Initialize GLCM counts
    matrix = np.zeros(
        (levels, levels),
        dtype=np.float64
    )

    # Count each pair (i, j)
    np.add.at(
        matrix,
        (reference.ravel(), neighbour.ravel()),
        1
    )

    # Symmetric GLCM
    if symmetric:

        matrix = matrix + matrix.T

    # Normalize to probabilities
    total = matrix.sum()

    if total == 0:
        raise ValueError("No valid pixel pairs")

    matrix /= total

    return matrix


# ==================================================
# 4. CALCULATE GLCM STATISTICS
# ==================================================

def calculate_glcm_statistics(matrix):

    matrix = np.asarray(
        matrix, dtype=np.float64
    )

    if (
        matrix.ndim != 2
        or matrix.shape[0] != matrix.shape[1]
        or matrix.size == 0
    ):
        raise ValueError("Expected a square GLCM")

    if not np.all(np.isfinite(matrix)):
        raise ValueError("Invalid GLCM values")

    if np.any(matrix < 0):
        raise ValueError("Negative GLCM probabilities")

    if not np.isclose(matrix.sum(), 1.0):
        raise ValueError("GLCM must be normalized")

    levels = matrix.shape[0]

    # Row and column indices
    i, j = np.indices(matrix.shape)

    # Squared gray-level difference
    difference_squared = (i - j) ** 2

    # ------------------------------------------
    # Contrast
    # ------------------------------------------

    contrast = np.sum(
        difference_squared * matrix
    )

    # ------------------------------------------
    # Homogeneity
    # ------------------------------------------

    homogeneity = np.sum(
        matrix / (1 + difference_squared)
    )

    # ------------------------------------------
    # Energy
    # ------------------------------------------

    energy = np.sqrt(
        np.sum(matrix ** 2)
    )

    # ------------------------------------------
    # Correlation
    # ------------------------------------------

    values = np.arange(
        levels, dtype=np.float64
    )

    # Marginal probability distributions
    p_i = matrix.sum(axis=1)

    p_j = matrix.sum(axis=0)

    mean_i = np.sum(values * p_i)

    mean_j = np.sum(values * p_j)

    std_i = np.sqrt(
        np.sum((values - mean_i) ** 2 * p_i)
    )

    std_j = np.sqrt(
        np.sum((values - mean_j) ** 2 * p_j)
    )

    denominator = std_i * std_j

    if denominator < 1e-12:

        # Convention for zero-variance matrices
        correlation = 1.0

    else:

        numerator = np.sum(
            (i - mean_i)
            * (j - mean_j)
            * matrix
        )

        correlation = numerator / denominator

        correlation = np.clip(
            correlation, -1.0, 1.0
        )

    # ------------------------------------------
    # Entropy
    # ------------------------------------------

    # Exclude zeros to avoid log2(0)
    positive = matrix[matrix > 0]

    entropy = -np.sum(
        positive * np.log2(positive)
    )

    return np.array([
        contrast,
        homogeneity,
        energy,
        correlation,
        entropy
    ], dtype=np.float64)


# ==================================================
# 5. COMPLETE GLCM FEATURE EXTRACTION
# ==================================================

def extract_glcm_features(
    image,
    levels=16,
    distances=(1, 2),
    angles=(0, 45, 90, 135)
):

    if image.dtype != np.uint8 or image.size == 0:
        raise ValueError("Expected non-empty uint8 image")

    # Convert RGB to grayscale
    if image.ndim == 3 and image.shape[2] == 3:

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2GRAY
        )

    elif image.ndim == 2:

        gray = image

    else:

        raise ValueError("Expected RGB or grayscale image")

    # Quantize grayscale image
    quantized = quantize_gray(
        gray, levels
    )

    features = []

    # Calculate five statistics for each GLCM
    for distance in distances:

        for angle in angles:

            matrix = calculate_glcm(
                quantized,
                levels=levels,
                distance=distance,
                angle=angle,
                symmetric=True
            )

            statistics = calculate_glcm_statistics(
                matrix
            )

            features.extend(statistics)

    return np.array(
        features, dtype=np.float32
    )


# ==================================================
# 6. FEATURE NAMES
# ==================================================

def get_glcm_feature_names(
    distances=(1, 2),
    angles=(0, 45, 90, 135)
):

    names = []

    statistics = [
        "contrast",
        "homogeneity",
        "energy",
        "correlation",
        "entropy"
    ]

    for distance in distances:

        for angle in angles:

            for statistic in statistics:

                names.append(
                    f"glcm_d{distance}_a{angle}_{statistic}"
                )

    return names
