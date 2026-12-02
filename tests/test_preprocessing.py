import numpy as np

from src.preprocessing import (
    resize_bilinear,
    mean_filter,
    gaussian_kernel,
    gaussian_filter,
    median_filter,
    calculate_histogram,
    stretch_intensity,
    contrast_stretching,
    equalize_intensity,
    histogram_equalization,
    normalize_intensity,
    intensity_normalization
)


# ==================================================
# BILINEAR RESIZING TESTS
# ==================================================

def test_known_values():

    image = np.array([
        [20, 60],
        [100, 140]
    ], dtype=np.uint8)

    result = resize_bilinear(image, 3, 3)

    expected = np.array([
        [20, 40, 60],
        [60, 80, 100],
        [100, 120, 140]
    ], dtype=np.uint8)

    np.testing.assert_array_equal(result, expected)


def test_rgb_dimensions():

    image = np.zeros(
        (500, 394, 3), dtype=np.uint8
    )

    for size in [128, 96, 64]:

        result = resize_bilinear(image, size, size)

        assert result.shape == (size, size, 3)
        assert result.dtype == np.uint8


def test_constant_image():

    image = np.full(
        (10, 10, 3), 150, dtype=np.uint8
    )

    result = resize_bilinear(image, 5, 5)

    assert np.all(result == 150)


def test_same_size():

    image = np.array([
        [10, 50],
        [100, 200]
    ], dtype=np.uint8)

    result = resize_bilinear(image, 2, 2)

    np.testing.assert_array_equal(result, image)


# ==================================================
# MEAN FILTER TESTS
# ==================================================

def test_mean_known_values():

    image = np.array([
        [0, 90],
        [90, 180]
    ], dtype=np.uint8)

    result = mean_filter(image, 3)

    expected = np.array([
        [60, 90],
        [90, 120]
    ], dtype=np.uint8)

    np.testing.assert_array_equal(result, expected)


def test_mean_constant_image():

    image = np.full(
        (10, 10, 3), 100, dtype=np.uint8
    )

    result = mean_filter(image, 3)

    assert np.all(result == 100)


def test_mean_rgb_dimensions():

    image = np.zeros(
        (128, 128, 3), dtype=np.uint8
    )

    result = mean_filter(image, 3)

    assert result.shape == image.shape
    assert result.dtype == np.uint8


def test_mean_impulse():

    image = np.zeros(
        (5, 5), dtype=np.uint8
    )

    image[2, 2] = 255

    result = mean_filter(image, 3)

    assert result[2, 2] == 28
    assert result[1, 1] == 28
    assert result[0, 0] == 0


# ==================================================
# GAUSSIAN FILTER TESTS
# ==================================================

def test_gaussian_kernel():

    kernel = gaussian_kernel(3, 1.0)

    assert kernel.shape == (3, 3)
    assert np.isclose(kernel.sum(), 1.0)
    assert np.all(kernel > 0)
    assert kernel[1, 1] == kernel.max()

    np.testing.assert_allclose(
        kernel, np.flip(kernel, axis=0)
    )

    np.testing.assert_allclose(
        kernel, np.flip(kernel, axis=1)
    )


def test_gaussian_constant_image():

    image = np.full(
        (10, 10, 3), 100, dtype=np.uint8
    )

    result = gaussian_filter(image, 3, 1.0)

    assert np.all(result == 100)


def test_gaussian_rgb_dimensions():

    image = np.zeros(
        (128, 128, 3), dtype=np.uint8
    )

    result = gaussian_filter(image, 3, 1.0)

    assert result.shape == image.shape
    assert result.dtype == np.uint8


def test_gaussian_impulse():

    image = np.zeros((5, 5), dtype=np.uint8)

    image[2, 2] = 255

    result = gaussian_filter(image, 3, 1.0)

    expected = np.array([
        [0,  0,  0,  0, 0],
        [0, 19, 32, 19, 0],
        [0, 32, 52, 32, 0],
        [0, 19, 32, 19, 0],
        [0,  0,  0,  0, 0]
    ], dtype=np.uint8)

    np.testing.assert_array_equal(result, expected)


# ==================================================
# MEDIAN FILTER TESTS
# ==================================================

def test_median_known_values():

    image = np.array([
        [20, 30, 40],
        [30, 150, 40],
        [20, 30, 45]
    ], dtype=np.uint8)

    result = median_filter(image, 3)

    assert result[1, 1] == 30


def test_median_constant_image():

    image = np.full(
        (10, 10, 3), 100, dtype=np.uint8
    )

    result = median_filter(image, 3)

    assert np.all(result == 100)


def test_median_rgb_dimensions():

    image = np.zeros(
        (128, 128, 3), dtype=np.uint8
    )

    image[:, :, 0] = 100
    image[:, :, 1] = 150
    image[:, :, 2] = 200

    result = median_filter(image, 3)

    assert result.shape == image.shape
    assert result.dtype == np.uint8

    np.testing.assert_array_equal(result, image)


def test_median_impulse():

    image = np.full(
        (5, 5), 50, dtype=np.uint8
    )

    image[2, 2] = 255
    image[1, 1] = 0

    result = median_filter(image, 3)

    assert np.all(result == 50)


# ==================================================
# HISTOGRAM AND CONTRAST STRETCHING TESTS
# ==================================================

def test_histogram_known_values():

    image = np.array([
        [10, 20],
        [20, 30]
    ], dtype=np.uint8)

    histogram = calculate_histogram(image)

    assert histogram.shape == (256,)
    assert histogram[10] == 1
    assert histogram[20] == 2
    assert histogram[30] == 1
    assert histogram.sum() == 4


def test_stretch_known_values():

    image = np.array([
        [50, 100, 150]
    ], dtype=np.uint8)

    result = stretch_intensity(image)

    expected = np.array([
        [0, 128, 255]
    ], dtype=np.uint8)

    np.testing.assert_array_equal(result, expected)


def test_stretch_constant_image():

    image = np.full(
        (10, 10), 100, dtype=np.uint8
    )

    result = contrast_stretching(image)

    np.testing.assert_array_equal(result, image)


def test_stretch_full_range():

    image = np.array([
        [0, 64],
        [128, 255]
    ], dtype=np.uint8)

    result = contrast_stretching(image)

    np.testing.assert_array_equal(result, image)


def test_stretch_rgb():

    image = np.array([
        [
            [50, 0, 0],
            [100, 0, 0],
            [150, 0, 0]
        ]
    ], dtype=np.uint8)

    original = image.copy()

    result = contrast_stretching(image)

    expected = np.array([
        [
            [0, 0, 0],
            [128, 0, 0],
            [255, 0, 0]
        ]
    ], dtype=np.uint8)

    assert result.shape == image.shape
    assert result.dtype == np.uint8

    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(image, original)


# ==================================================
# HISTOGRAM EQUALIZATION TESTS
# ==================================================

def test_equalization_known_values():

    image = np.array([
        [10, 10, 20, 20],
        [20, 30, 40, 40]
    ], dtype=np.uint8)

    result = equalize_intensity(image)

    expected = np.array([
        [0, 0, 128, 128],
        [128, 170, 255, 255]
    ], dtype=np.uint8)

    np.testing.assert_array_equal(result, expected)


def test_equalization_constant_image():

    image = np.full(
        (10, 10), 100, dtype=np.uint8
    )

    result = histogram_equalization(image)

    np.testing.assert_array_equal(result, image)


def test_equalization_rgb():

    image = np.array([
        [
            [50, 0, 0],
            [50, 0, 0],
            [100, 0, 0],
            [150, 0, 0]
        ]
    ], dtype=np.uint8)

    original = image.copy()

    result = histogram_equalization(image)

    expected = np.array([
        [
            [0, 0, 0],
            [0, 0, 0],
            [128, 0, 0],
            [255, 0, 0]
        ]
    ], dtype=np.uint8)

    assert result.shape == image.shape
    assert result.dtype == np.uint8

    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(image, original)


def test_equalization_full_range():

    image = np.array([
        [0, 0, 10],
        [10, 10, 255]
    ], dtype=np.uint8)

    result = histogram_equalization(image)

    expected = np.array([
        [0, 0, 191],
        [191, 191, 255]
    ], dtype=np.uint8)

    np.testing.assert_array_equal(result, expected)


# ==================================================
# INTENSITY NORMALIZATION TESTS
# ==================================================

def test_normalization_known_values():

    image = np.array([
        [50, 150]
    ], dtype=np.uint8)

    result = normalize_intensity(image)

    expected = np.array([
        [78, 178]
    ], dtype=np.uint8)

    np.testing.assert_array_equal(result, expected)

    assert result.mean() == 128
    assert result.std() == 50


def test_normalization_constant_image():

    image = np.full(
        (10, 10), 100, dtype=np.uint8
    )

    result = intensity_normalization(image)

    np.testing.assert_array_equal(result, image)

    rgb = np.full(
        (10, 10, 3), [100, 70, 40], dtype=np.uint8
    )

    np.testing.assert_array_equal(
        intensity_normalization(rgb), rgb
    )


def test_normalization_brightness_invariance():

    dark = np.array([
        [30, 50, 70]
    ], dtype=np.uint8)

    bright = np.array([
        [130, 150, 170]
    ], dtype=np.uint8)

    dark_normalized = normalize_intensity(dark)
    bright_normalized = normalize_intensity(bright)

    expected = np.array([
        [67, 128, 189]
    ], dtype=np.uint8)

    np.testing.assert_array_equal(
        dark_normalized, expected
    )

    np.testing.assert_array_equal(
        dark_normalized, bright_normalized
    )


def test_normalization_rgb():

    image = np.array([
        [
            [50, 0, 0],
            [150, 0, 0]
        ]
    ], dtype=np.uint8)

    original = image.copy()

    result = intensity_normalization(image)

    expected = np.array([
        [
            [78, 0, 0],
            [178, 0, 0]
        ]
    ], dtype=np.uint8)

    assert result.shape == image.shape
    assert result.dtype == np.uint8

    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(image, original)


def test_normalization_clipping():

    image = np.full(
        (10, 10), 100, dtype=np.uint8
    )

    image[0, 0] = 0
    image[0, 1] = 255

    result = normalize_intensity(image)

    assert result.dtype == np.uint8
    assert result[0, 0] == 0
    assert result[0, 1] == 255
