import numpy as np

from src.glcm_features import (
    quantize_gray,
    get_glcm_offset,
    calculate_glcm,
    calculate_glcm_statistics,
    extract_glcm_features,
    get_glcm_feature_names
)


# ==================================================
# TEST 1: QUANTIZATION
# ==================================================

def test_quantization():

    gray = np.array([
        [0, 15, 16],
        [31, 240, 255]
    ], dtype=np.uint8)

    result = quantize_gray(
        gray, levels=16
    )

    expected = np.array([
        [0, 0, 1],
        [1, 15, 15]
    ])

    np.testing.assert_array_equal(
        result, expected
    )


# ==================================================
# TEST 2: DIRECTION OFFSETS
# ==================================================

def test_direction_offsets():

    assert get_glcm_offset(1, 0) == (0, 1)

    assert get_glcm_offset(1, 45) == (-1, 1)

    assert get_glcm_offset(1, 90) == (-1, 0)

    assert get_glcm_offset(1, 135) == (-1, -1)

    assert get_glcm_offset(2, 45) == (-2, 2)


# ==================================================
# TEST 3: KNOWN GLCM MATRIX
# ==================================================

def test_known_glcm():

    image = np.array([
        [0, 0, 1],
        [0, 1, 1],
        [2, 2, 1]
    ])

    result = calculate_glcm(
        image,
        levels=3,
        distance=1,
        angle=0,
        symmetric=True
    )

    expected = np.array([
        [2, 2, 0],
        [2, 2, 1],
        [0, 1, 2]
    ], dtype=float) / 12

    np.testing.assert_allclose(
        result,
        expected
    )

    assert np.isclose(result.sum(), 1.0)

    np.testing.assert_allclose(
        result, result.T
    )


# ==================================================
# TEST 4: DIAGONAL PIXEL PAIRS
# ==================================================

def test_diagonal_pairs():

    image = np.arange(9).reshape(3, 3)

    result = calculate_glcm(
        image,
        levels=9,
        distance=1,
        angle=45,
        symmetric=False
    )

    expected = np.zeros((9, 9))

    expected[3, 1] = 0.25

    expected[4, 2] = 0.25

    expected[6, 4] = 0.25

    expected[7, 5] = 0.25

    np.testing.assert_allclose(
        result,
        expected
    )


# ==================================================
# TEST 5: CONSTANT IMAGE
# ==================================================

def test_constant_image():

    image = np.full(
        (10, 10), 5,
        dtype=np.int32
    )

    matrix = calculate_glcm(image)

    assert matrix[5, 5] == 1.0

    statistics = calculate_glcm_statistics(
        matrix
    )

    expected = [
        0.0,   # Contrast
        1.0,   # Homogeneity
        1.0,   # Energy
        1.0,   # Correlation convention
        0.0    # Entropy
    ]

    np.testing.assert_allclose(
        statistics,
        expected
    )


# ==================================================
# TEST 6: KNOWN STATISTICAL VALUES
# ==================================================

def test_known_statistics():

    matrix = np.array([
        [0.0, 0.5],
        [0.5, 0.0]
    ])

    result = calculate_glcm_statistics(
        matrix
    )

    expected = [
        1.0,
        0.5,
        np.sqrt(0.5),
        -1.0,
        1.0
    ]

    np.testing.assert_allclose(
        result,
        expected
    )


# ==================================================
# TEST 7: FEATURE VECTOR DIMENSIONS
# ==================================================

def test_feature_dimensions():

    rng = np.random.default_rng(42)

    for size in [128, 96, 64]:

        image = rng.integers(
            0, 256,
            size=(size, size, 3),
            dtype=np.uint8
        )

        original = image.copy()

        features = extract_glcm_features(
            image
        )

        assert features.shape == (40,)

        assert features.dtype == np.float32

        assert np.all(np.isfinite(features))

        statistics = features.reshape(8, 5)

        # Check valid statistic ranges
        assert np.all(statistics[:, 0] >= 0)

        assert np.all(statistics[:, 1] >= 0)
        assert np.all(statistics[:, 1] <= 1)

        assert np.all(statistics[:, 2] >= 0)
        assert np.all(statistics[:, 2] <= 1)

        assert np.all(statistics[:, 3] >= -1)
        assert np.all(statistics[:, 3] <= 1)

        assert np.all(statistics[:, 4] >= 0)

        np.testing.assert_array_equal(
            image, original
        )


# ==================================================
# TEST 8: FEATURE NAMES
# ==================================================

def test_feature_names():

    names = get_glcm_feature_names()

    assert len(names) == 40

    assert len(set(names)) == 40

    assert names[0] == "glcm_d1_a0_contrast"

    assert names[-1] == "glcm_d2_a135_entropy"
