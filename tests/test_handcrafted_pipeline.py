import numpy as np
import pytest

from src.preprocessing import (
    resize_bilinear,
    gaussian_filter,
    contrast_stretching,
    intensity_normalization
)

from src.colour_features import (
    extract_colour_features
)

from src.handcrafted_pipeline import (
    PreprocessingConfig,
    preprocess_image,
    extract_handcrafted_features,
    get_handcrafted_feature_names,
    process_image
)


def create_test_image():

    rng = np.random.default_rng(42)

    return rng.integers(
        0, 256,
        size=(100, 120, 3),
        dtype=np.uint8
    )


# ==================================================
# TEST 1: BASELINE PREPROCESSING
# ==================================================

def test_baseline_preprocessing():

    image = create_test_image()

    config = PreprocessingConfig()

    result = preprocess_image(
        image,
        config
    )

    expected = resize_bilinear(
        image, 128, 128
    )

    np.testing.assert_array_equal(
        result,
        expected
    )


# ==================================================
# TEST 2: PREPROCESSING EXECUTION ORDER
# ==================================================

def test_preprocessing_order():

    image = create_test_image()

    config = PreprocessingConfig(
        size=96,
        filter_type="gaussian",
        contrast_type="stretch",
        normalize=True
    )

    result = preprocess_image(
        image,
        config
    )

    expected = resize_bilinear(
        image, 96, 96
    )

    expected = gaussian_filter(
        expected,
        kernel_size=3,
        sigma=1.0
    )

    expected = contrast_stretching(
        expected
    )

    expected = intensity_normalization(
        expected,
        target_mean=128.0,
        target_std=50.0
    )

    np.testing.assert_array_equal(
        result,
        expected
    )


# ==================================================
# TEST 3: ALL FEATURE DIMENSIONS
# ==================================================

def test_handcrafted_dimensions():

    image = create_test_image()

    expected_counts = {
        128: 8434,
        96: 4690,
        64: 2098
    }

    for size, total in expected_counts.items():

        config = PreprocessingConfig(
            size=size
        )

        processed, features = process_image(
            image,
            config
        )

        assert processed.shape == (
            size, size, 3
        )

        assert features["colour"].shape == (88,)

        assert features["lbp"].shape == (170,)

        assert features["glcm"].shape == (40,)

        assert features["pooled_hog"].shape == (36,)

        assert features["hog"].shape == (
            total - 334,
        )

        assert features["all_handcrafted"].shape == (
            total,
        )

        names = get_handcrafted_feature_names(size)

        for key, vector in features.items():

            assert vector.dtype == np.float32

            assert np.all(np.isfinite(vector))

            assert len(vector) == len(names[key])

            assert len(names[key]) == len(set(names[key]))


# ==================================================
# TEST 4: CONCATENATION AND CONSISTENCY
# ==================================================

def test_feature_concatenation():

    image = create_test_image()

    config = PreprocessingConfig()

    processed = preprocess_image(
        image,
        config
    )

    features = extract_handcrafted_features(
        processed
    )

    combined = features["all_handcrafted"]

    np.testing.assert_array_equal(
        combined[:88],
        extract_colour_features(processed)
    )

    expected = np.concatenate([
        features["colour"],
        features["lbp"],
        features["glcm"],
        features["hog"],
        features["pooled_hog"]
    ])

    np.testing.assert_array_equal(
        combined,
        expected
    )


# ==================================================
# TEST 5: INVALID CONFIGURATION
# ==================================================

def test_invalid_configuration():

    with pytest.raises(ValueError):

        PreprocessingConfig(size=100)

    with pytest.raises(ValueError):

        PreprocessingConfig(
            filter_type="invalid"
        )

    with pytest.raises(ValueError):

        PreprocessingConfig(
            contrast_type="invalid"
        )
