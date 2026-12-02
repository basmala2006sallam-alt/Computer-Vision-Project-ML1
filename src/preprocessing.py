import numpy as np
import cv2


# ==================================================
# 1. BILINEAR RESIZING
# ==================================================

def resize_bilinear(image, new_height, new_width):

    old_height, old_width = image.shape[:2]

    y = np.linspace(0, old_height - 1, new_height)
    x = np.linspace(0, old_width - 1, new_width)

    y0 = np.floor(y).astype(int)
    x0 = np.floor(x).astype(int)

    y1 = np.minimum(y0 + 1, old_height - 1)
    x1 = np.minimum(x0 + 1, old_width - 1)

    dy = (y - y0)[:, None]
    dx = (x - x0)[None, :]

    p00 = image[y0[:, None], x0[None, :]].astype(float)
    p01 = image[y0[:, None], x1[None, :]].astype(float)
    p10 = image[y1[:, None], x0[None, :]].astype(float)
    p11 = image[y1[:, None], x1[None, :]].astype(float)

    if image.ndim == 3:
        dx = dx[:, :, None]
        dy = dy[:, :, None]

    top = (1 - dx) * p00 + dx * p01
    bottom = (1 - dx) * p10 + dx * p11

    resized = (1 - dy) * top + dy * bottom

    return np.clip(
        np.round(resized), 0, 255
    ).astype(np.uint8)


# ==================================================
# 2. MEAN FILTER
# ==================================================

def mean_filter(image, kernel_size=3):

    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("Kernel size must be positive and odd")

    height, width = image.shape[:2]
    pad = kernel_size // 2

    if image.ndim == 3:
        padded = np.pad(
            image,
            ((pad, pad), (pad, pad), (0, 0)),
            mode="edge"
        )
    else:
        padded = np.pad(
            image,
            ((pad, pad), (pad, pad)),
            mode="edge"
        )

    result = np.zeros(image.shape, dtype=np.float64)

    for i in range(kernel_size):
        for j in range(kernel_size):

            result += padded[
                i:i + height,
                j:j + width
            ]

    result = result / (kernel_size ** 2)

    return np.clip(
        np.round(result), 0, 255
    ).astype(np.uint8)


# ==================================================
# 3. GAUSSIAN KERNEL
# ==================================================

def gaussian_kernel(kernel_size=3, sigma=1.0):

    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("Kernel size must be positive and odd")

    if sigma <= 0:
        raise ValueError("Sigma must be positive")

    pad = kernel_size // 2

    coordinates = np.arange(-pad, pad + 1)

    x, y = np.meshgrid(coordinates, coordinates)

    kernel = np.exp(
        -(x**2 + y**2) / (2 * sigma**2)
    )

    return kernel / kernel.sum()


# ==================================================
# 4. GAUSSIAN FILTER
# ==================================================

def gaussian_filter(image, kernel_size=3, sigma=1.0):

    kernel = gaussian_kernel(kernel_size, sigma)

    height, width = image.shape[:2]
    pad = kernel_size // 2

    if image.ndim == 3:
        padded = np.pad(
            image,
            ((pad, pad), (pad, pad), (0, 0)),
            mode="edge"
        )
    else:
        padded = np.pad(
            image,
            ((pad, pad), (pad, pad)),
            mode="edge"
        )

    result = np.zeros(image.shape, dtype=np.float64)

    for i in range(kernel_size):
        for j in range(kernel_size):

            result += kernel[i, j] * padded[
                i:i + height,
                j:j + width
            ]

    return np.clip(
        np.round(result), 0, 255
    ).astype(np.uint8)


# ==================================================
# 5. MEDIAN FILTER
# ==================================================

def median_filter(image, kernel_size=3):

    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("Kernel size must be positive and odd")

    height, width = image.shape[:2]
    pad = kernel_size // 2

    if image.ndim == 3:
        padded = np.pad(
            image,
            ((pad, pad), (pad, pad), (0, 0)),
            mode="edge"
        )
    else:
        padded = np.pad(
            image,
            ((pad, pad), (pad, pad)),
            mode="edge"
        )

    neighbours = []

    for i in range(kernel_size):
        for j in range(kernel_size):

            neighbours.append(
                padded[
                    i:i + height,
                    j:j + width
                ]
            )

    neighbours = np.stack(neighbours, axis=0)

    sorted_values = np.sort(neighbours, axis=0)

    middle_index = (kernel_size ** 2) // 2

    return sorted_values[middle_index].astype(np.uint8)


# ==================================================
# 6. HISTOGRAM FROM SCRATCH
# ==================================================

def calculate_histogram(channel):

    if channel.ndim != 2:
        raise ValueError("Expected a single-channel image")

    if channel.dtype != np.uint8:
        raise ValueError("Expected uint8 pixel values")

    histogram = np.zeros(256, dtype=np.int64)

    np.add.at(histogram, channel.ravel(), 1)

    return histogram


# ==================================================
# 7. CONTRAST STRETCHING - SINGLE CHANNEL
# ==================================================

def stretch_intensity(channel):

    histogram = calculate_histogram(channel)

    nonzero = np.flatnonzero(histogram)

    if nonzero.size == 0:
        return channel.copy()

    minimum = float(nonzero[0])
    maximum = float(nonzero[-1])

    if maximum == minimum:
        return channel.copy()

    stretched = (
        (channel.astype(np.float64) - minimum)
        / (maximum - minimum)
    ) * 255.0

    return np.clip(
        np.round(stretched), 0, 255
    ).astype(np.uint8)


# ==================================================
# 8. CONTRAST STRETCHING - RGB OR GRAYSCALE
# ==================================================

def contrast_stretching(image):

    if image.ndim == 2:
        return stretch_intensity(image)

    hsv = cv2.cvtColor(
        image, cv2.COLOR_RGB2HSV
    )

    hsv[:, :, 2] = stretch_intensity(
        hsv[:, :, 2]
    )

    return cv2.cvtColor(
        hsv, cv2.COLOR_HSV2RGB
    )


# ==================================================
# 9. HISTOGRAM EQUALIZATION - SINGLE CHANNEL
# ==================================================

def equalize_intensity(channel):

    histogram = calculate_histogram(channel)

    total_pixels = channel.size

    if total_pixels == 0:
        return channel.copy()

    cdf = np.cumsum(histogram)

    nonzero = cdf[cdf > 0]

    cdf_min = nonzero[0]

    if total_pixels == cdf_min:
        return channel.copy()

    mapping = (
        (cdf.astype(np.float64) - cdf_min)
        / (total_pixels - cdf_min)
    ) * 255.0

    mapping = np.clip(
        np.round(mapping), 0, 255
    ).astype(np.uint8)

    return mapping[channel]


# ==================================================
# 10. HISTOGRAM EQUALIZATION - RGB OR GRAYSCALE
# ==================================================

def histogram_equalization(image):

    if image.ndim == 2:
        return equalize_intensity(image)

    hsv = cv2.cvtColor(
        image, cv2.COLOR_RGB2HSV
    )

    hsv[:, :, 2] = equalize_intensity(
        hsv[:, :, 2]
    )

    return cv2.cvtColor(
        hsv, cv2.COLOR_HSV2RGB
    )


# ==================================================
# 11. INTENSITY NORMALIZATION - SINGLE CHANNEL
# ==================================================

def normalize_intensity(
    channel,
    target_mean=128.0,
    target_std=50.0
):

    # Validate input
    if channel.ndim != 2 or channel.dtype != np.uint8:
        raise ValueError("Expected a single-channel uint8 image")

    if not np.isfinite(target_mean) or not 0 <= target_mean <= 255:
        raise ValueError("Target mean must be in [0, 255]")

    if not np.isfinite(target_std) or target_std <= 0:
        raise ValueError("Target standard deviation must be positive")

    if channel.size == 0:
        return channel.copy()

    # Convert to floating point
    values = channel.astype(np.float64)

    # Calculate per-image statistics
    mean = values.mean()
    std = values.std()

    # Handle constant-intensity images
    if std == 0:
        return channel.copy()

    # Z-score normalization
    z = (values - mean) / std

    # Map to target brightness and contrast
    normalized = target_mean + target_std * z

    # Return valid pixel values
    return np.clip(
        np.round(normalized), 0, 255
    ).astype(np.uint8)


# ==================================================
# 12. INTENSITY NORMALIZATION - RGB OR GRAYSCALE
# ==================================================

def intensity_normalization(
    image,
    target_mean=128.0,
    target_std=50.0
):

    # Grayscale image
    if image.ndim == 2:

        return normalize_intensity(
            image, target_mean, target_std
        )

    # Convert RGB to HSV
    hsv = cv2.cvtColor(
        image, cv2.COLOR_RGB2HSV
    )

    # Extract Value channel
    value = hsv[:, :, 2]

    # Normalize the Value channel only
    normalized = normalize_intensity(
        value, target_mean, target_std
    )

    # Avoid unnecessary colour conversion
    if np.array_equal(value, normalized):
        return image.copy()

    hsv[:, :, 2] = normalized

    # Convert back to RGB
    return cv2.cvtColor(
        hsv, cv2.COLOR_HSV2RGB
    )
