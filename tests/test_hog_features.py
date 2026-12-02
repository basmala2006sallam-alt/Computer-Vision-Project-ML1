import numpy as np

from src.hog_features import (
    calculate_gradients,
    calculate_cell_histograms,
    normalize_hog_block,
    compute_hog,
    extract_hog_features,
    extract_pooled_hog_features,
    extract_hog_and_pooled,
    pool_hog_blocks,
    get_hog_feature_names,
    get_pooled_hog_feature_names
)


# ==================================================
# TEST 1: KNOWN GRADIENTS
# ==================================================

def test_known_gradients():

    horizontal = np.tile(
        np.arange(5, dtype=np.uint8) * 10,
        (5, 1)
    )

    magnitude, orientation = (
        calculate_gradients(horizontal)
    )

    np.testing.assert_allclose(
        magnitude[1:-1, 1:-1],
        20
    )

    np.testing.assert_allclose(
        orientation[1:-1, 1:-1],
        0
    )

    vertical = horizontal.T.copy()

    magnitude, orientation = (
        calculate_gradients(vertical)
    )

    np.testing.assert_allclose(
        magnitude[1:-1, 1:-1],
        20
    )

    np.testing.assert_allclose(
        orientation[1:-1, 1:-1],
        90
    )


# ==================================================
# TEST 2: ORIENTATION INTERPOLATION
# ==================================================

def test_orientation_interpolation():

    magnitude = np.full((2, 2), 10.0)

    orientation = np.full((2, 2), 50.0)

    histograms = calculate_cell_histograms(
        magnitude,
        orientation,
        cell_size=2,
        bins=9
    )

    expected = np.zeros(9)

    expected[2] = 20.0
    expected[3] = 20.0

    np.testing.assert_allclose(
        histograms[0, 0],
        expected
    )

    # Check interpolation across the 180-degree boundary
    orientation = np.full((2, 2), 170.0)

    histograms = calculate_cell_histograms(
        magnitude,
        orientation,
        cell_size=2,
        bins=9
    )

    expected = np.zeros(9)

    expected[8] = 20.0
    expected[0] = 20.0

    np.testing.assert_allclose(
        histograms[0, 0],
        expected
    )


# ==================================================
# TEST 3: CELL ASSIGNMENT
# ==================================================

def test_cell_assignment():

    magnitude = np.array([
        [1, 1, 2, 2],
        [1, 1, 2, 2],
        [3, 3, 4, 4],
        [3, 3, 4, 4]
    ], dtype=float)

    orientation = np.zeros((4, 4))

    histograms = calculate_cell_histograms(
        magnitude,
        orientation,
        cell_size=2,
        bins=9
    )

    assert histograms.shape == (2, 2, 9)

    np.testing.assert_allclose(
        histograms[:, :, 0],
        [[4, 8], [12, 16]]
    )

    np.testing.assert_allclose(
        histograms[:, :, 1:],
        0
    )


# ==================================================
# TEST 4: BLOCK NORMALIZATION
# ==================================================

def test_block_normalization():

    block = np.array([
        3.0, 3.0, 0.0
    ])

    normalized = normalize_hog_block(block)

    expected = np.array([
        1 / np.sqrt(2),
        1 / np.sqrt(2),
        0.0
    ])

    np.testing.assert_allclose(
        normalized,
        expected,
        atol=1e-6
    )

    assert np.isclose(
        np.linalg.norm(normalized),
        1.0
    )


# ==================================================
# TEST 5: CONSTANT IMAGE
# ==================================================

def test_constant_image():

    image = np.full(
        (128, 128, 3),
        100,
        dtype=np.uint8
    )

    magnitude, _, _, _ = compute_hog(image)

    hog, pooled = extract_hog_and_pooled(image)

    assert np.all(magnitude == 0)

    assert np.all(hog == 0)

    assert np.all(pooled == 0)

    assert np.all(np.isfinite(hog))

    assert np.all(np.isfinite(pooled))


# ==================================================
# TEST 6: DESCRIPTOR DIMENSIONS
# ==================================================

def test_feature_dimensions():

    rng = np.random.default_rng(42)

    expected_sizes = {
        128: 8100,
        96: 4356,
        64: 1764
    }

    for size, expected in expected_sizes.items():

        image = rng.integers(
            0, 256,
            size=(size, size, 3),
            dtype=np.uint8
        )

        original = image.copy()

        hog, pooled = extract_hog_and_pooled(image)

        assert hog.shape == (expected,)

        assert pooled.shape == (36,)

        assert hog.dtype == np.float32

        assert pooled.dtype == np.float32

        assert np.all(np.isfinite(hog))

        assert np.all(np.isfinite(pooled))

        np.testing.assert_array_equal(
            image,
            original
        )


# ==================================================
# TEST 7: POOLED HOG
# ==================================================

def test_pooled_hog():

    blocks = np.array([
        [[1, 2, 3], [3, 4, 5]],
        [[5, 6, 7], [7, 8, 9]]
    ], dtype=float)

    pooled = pool_hog_blocks(blocks)

    np.testing.assert_allclose(
        pooled,
        [4, 5, 6]
    )


# ==================================================
# TEST 8: SEPARATE AND COMBINED FUNCTIONS
# ==================================================

def test_descriptor_consistency():

    rng = np.random.default_rng(42)

    image = rng.integers(
        0, 256,
        size=(64, 64, 3),
        dtype=np.uint8
    )

    hog, pooled = extract_hog_and_pooled(image)

    np.testing.assert_allclose(
        hog,
        extract_hog_features(image)
    )

    np.testing.assert_allclose(
        pooled,
        extract_pooled_hog_features(image)
    )


# ==================================================
# TEST 9: FEATURE NAMES
# ==================================================

def test_feature_names():

    for size, expected in [
        (128, 8100),
        (96, 4356),
        (64, 1764)
    ]:

        names = get_hog_feature_names(
            (size, size)
        )

        assert len(names) == expected

        assert len(set(names)) == expected

    pooled_names = get_pooled_hog_feature_names()

    assert len(pooled_names) == 36

    assert len(set(pooled_names)) == 36

    assert pooled_names[0] == (
        "pooled_hog_cr0_cc0_bin00"
    )
