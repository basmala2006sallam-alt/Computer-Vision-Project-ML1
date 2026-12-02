import numpy as np

from src.colour_features import (
    calculate_statistics,
    colour_histogram,
    extract_colour_features,
    get_colour_feature_names
)


# ==================================================
# 1. STATISTICS TESTS
# ==================================================

def test_statistics_known_values():

    channel = np.array([
        [0, 0],
        [0, 4]
    ], dtype=np.uint8)

    expected = np.array([
        1.0,
        np.sqrt(3),
        2 / np.sqrt(3),
        7 / 3
    ])

    result = calculate_statistics(channel)

    np.testing.assert_allclose(
        result, expected
    )


def test_statistics_constant_channel():

    channel = np.full(
        (10, 10), 100, dtype=np.uint8
    )

    result = calculate_statistics(channel)

    np.testing.assert_array_equal(
        result, [100, 0, 0, 0]
    )


# ==================================================
# 2. HISTOGRAM TESTS
# ==================================================

def test_histogram_known_values():

    channel = np.array([
        [0, 15],
        [16, 255]
    ], dtype=np.uint8)

    histogram = colour_histogram(
        channel,
        bins=16,
        value_range=256
    )

    expected = np.zeros(16)

    expected[[0, 1, 15]] = [
        0.5, 0.25, 0.25
    ]

    np.testing.assert_array_equal(
        histogram, expected
    )

    assert np.isclose(histogram.sum(), 1.0)


def test_hue_histogram():

    channel = np.array([
        [0, 60],
        [120, 179]
    ], dtype=np.uint8)

    histogram = colour_histogram(
        channel,
        bins=16,
        value_range=180
    )

    expected = np.zeros(16)

    expected[[0, 5, 10, 15]] = 0.25

    np.testing.assert_array_equal(
        histogram, expected
    )

    assert np.isclose(histogram.sum(), 1.0)


# ==================================================
# 3. COMPLETE FEATURE VECTOR TESTS
# ==================================================

def test_colour_feature_dimensions():

    for size in [128, 96, 64]:

        image = np.zeros(
            (size, size, 3),
            dtype=np.uint8
        )

        features = extract_colour_features(image)

        assert features.shape == (88,)

        assert features.dtype == np.float32

        assert np.all(np.isfinite(features))


def test_colour_features_known_rgb():

    # Create a pure red image
    image = np.zeros(
        (10, 10, 3),
        dtype=np.uint8
    )

    image[:, :, 0] = 255

    original = image.copy()

    features = extract_colour_features(image)

    # Check RGB and HSV means
    np.testing.assert_array_equal(
        features[[0, 4, 8, 12, 16, 20]],
        [255, 0, 0, 0, 255, 255]
    )

    # Check histogram values
    assert features[39] == 1.0
    assert features[40] == 1.0
    assert features[56] == 1.0
    assert features[72] == 1.0

    # Each histogram must sum to one
    for start in [24, 40, 56, 72]:

        assert np.isclose(
            features[start:start + 16].sum(),
            1.0
        )

    # Check that input remains unchanged
    np.testing.assert_array_equal(
        image, original
    )


def test_colour_feature_names():

    names = get_colour_feature_names()

    assert len(names) == 88

    assert len(set(names)) == 88

    assert names[0] == "colour_R_mean"

    assert names[-1] == "colour_H_hist_bin_15"
