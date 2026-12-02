import numpy as np

from src.lbp_features import (
    uniform_lbp_codes,
    calculate_lbp_map,
    lbp_histogram,
    describe_lbp_map,
    extract_lbp_features,
    get_lbp_feature_names
)


# ==================================================
# TEST 1: KNOWN UNIFORM AND NON-UNIFORM PATTERNS
# ==================================================

def test_uniform_lbp_codes():

    bits = np.array([
        [0, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 0, 0, 0, 0],
        [1, 0, 1, 0, 1, 0, 1, 0],
        [1, 0, 0, 0, 0, 0, 0, 1]
    ])

    expected = np.array([
        0, 8, 4, 9, 2
    ])

    result = uniform_lbp_codes(bits)

    np.testing.assert_array_equal(
        result,
        expected
    )


# ==================================================
# TEST 2: ROTATION INVARIANCE OF BINARY PATTERNS
# ==================================================

def test_rotation_invariance():

    bits = np.array([
        [1, 1, 1, 0, 0, 0, 0, 0]
    ])

    for shift in range(8):

        rotated = np.roll(
            bits,
            shift,
            axis=-1
        )

        result = uniform_lbp_codes(rotated)

        assert result[0] == 3


# ==================================================
# TEST 3: KNOWN CENTER PIXELS
# ==================================================

def test_known_lbp_map():

    # Dark center surrounded by brighter pixels
    image = np.full(
        (3, 3),
        200,
        dtype=np.uint8
    )

    image[1, 1] = 100

    lbp_map = calculate_lbp_map(image)

    assert lbp_map.shape == (1, 1)

    assert lbp_map[0, 0] == 8

    # Bright center surrounded by darker pixels
    image = np.full(
        (3, 3),
        50,
        dtype=np.uint8
    )

    image[1, 1] = 200

    lbp_map = calculate_lbp_map(image)

    assert lbp_map[0, 0] == 0


# ==================================================
# TEST 4: CONSTANT IMAGE
# ==================================================

def test_constant_image():

    image = np.full(
        (10, 10),
        100,
        dtype=np.uint8
    )

    lbp_map = calculate_lbp_map(image)

    assert lbp_map.shape == (8, 8)

    assert np.all(lbp_map == 8)

    histogram = lbp_histogram(lbp_map)

    expected = np.zeros(10)

    expected[8] = 1.0

    np.testing.assert_array_equal(
        histogram,
        expected
    )


# ==================================================
# TEST 5: FEATURE SIZE AND NORMALIZATION
# ==================================================

def test_lbp_feature_dimensions():

    for size in [128, 96, 64]:

        image = np.zeros(
            (size, size, 3),
            dtype=np.uint8
        )

        features = extract_lbp_features(image)

        assert features.shape == (170,)

        assert features.dtype == np.float32

        assert np.all(np.isfinite(features))

        # Verify all 17 histograms
        histograms = features.reshape(17, 10)

        np.testing.assert_allclose(
            histograms.sum(axis=1),
            np.ones(17)
        )

    names = get_lbp_feature_names()

    assert len(names) == 170

    assert len(set(names)) == 170


# ==================================================
# TEST 6: GLOBAL AND GRID HISTOGRAM ORDER
# ==================================================

def test_grid_histograms():

    lbp_map = np.array([
        [0, 0, 1, 1],
        [0, 0, 1, 1],
        [2, 2, 9, 9],
        [2, 2, 9, 9]
    ])

    features = describe_lbp_map(
        lbp_map,
        neighbours=8,
        grid_size=2
    )

    histograms = features.reshape(5, 10)

    expected_global = np.zeros(10)

    expected_global[[0, 1, 2, 9]] = 0.25

    np.testing.assert_array_equal(
        histograms[0],
        expected_global
    )

    for i, code in enumerate([0, 1, 2, 9]):

        expected = np.zeros(10)

        expected[code] = 1.0

        np.testing.assert_array_equal(
            histograms[i + 1],
            expected
        )


# ==================================================
# TEST 7: BRIGHTNESS SHIFT INVARIANCE
# ==================================================

def test_brightness_invariance():

    image = np.array([
        [20, 30, 40, 50],
        [60, 70, 80, 90],
        [30, 50, 70, 90],
        [20, 40, 60, 80]
    ], dtype=np.uint8)

    brighter_image = image + 50

    lbp_original = calculate_lbp_map(image)

    lbp_brighter = calculate_lbp_map(
        brighter_image
    )

    np.testing.assert_array_equal(
        lbp_original,
        lbp_brighter
    )
