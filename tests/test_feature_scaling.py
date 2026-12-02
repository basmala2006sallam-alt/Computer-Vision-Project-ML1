import numpy as np

from src.feature_scaling import (
    fit_standardizer,
    transform_features
)


# ==================================================
# TEST 1: KNOWN STANDARDIZATION PARAMETERS
# ==================================================

def test_fit_standardizer():

    X_train = np.array([
        [100, 0.2],
        [120, 0.4],
        [140, 0.6]
    ])

    mean, scale = fit_standardizer(X_train)

    expected_mean = np.array([
        120, 0.4
    ])

    expected_scale = np.array([
        np.sqrt(800 / 3),
        np.sqrt(0.08 / 3)
    ])

    np.testing.assert_allclose(
        mean, expected_mean
    )

    np.testing.assert_allclose(
        scale, expected_scale
    )


# ==================================================
# TEST 2: TRAIN MEAN AND STD
# ==================================================

def test_standardized_train_statistics():

    X_train = np.array([
        [100, 0.2],
        [120, 0.4],
        [140, 0.6]
    ])

    mean, scale = fit_standardizer(X_train)

    X_scaled = transform_features(
        X_train, mean, scale
    )

    np.testing.assert_allclose(
        X_scaled.mean(axis=0),
        [0, 0],
        atol=1e-8
    )

    np.testing.assert_allclose(
        X_scaled.std(axis=0),
        [1, 1],
        atol=1e-8
    )


# ==================================================
# TEST 3: CONSTANT FEATURES
# ==================================================

def test_constant_feature():

    X_train = np.array([
        [50, 10],
        [50, 20],
        [50, 30]
    ])

    mean, scale = fit_standardizer(X_train)

    X_scaled = transform_features(
        X_train, mean, scale
    )

    assert scale[0] == 1.0

    np.testing.assert_array_equal(
        X_scaled[:, 0],
        [0, 0, 0]
    )

    assert np.all(np.isfinite(X_scaled))


# ==================================================
# TEST 4: VALIDATION USES TRAIN PARAMETERS
# ==================================================

def test_validation_uses_train_parameters():

    X_train = np.array([
        [10],
        [30]
    ])

    X_val = np.array([
        [40],
        [60]
    ])

    mean, scale = fit_standardizer(X_train)

    X_val_scaled = transform_features(
        X_val, mean, scale
    )

    expected = np.array([
        [2],
        [4]
    ])

    np.testing.assert_allclose(
        X_val_scaled,
        expected
    )


# ==================================================
# TEST 5: INPUT MATRIX REMAINS UNCHANGED
# ==================================================

def test_shape_and_input_unchanged():

    X_train = np.array([
        [100, 0.2],
        [120, 0.4],
        [140, 0.6]
    ])

    original = X_train.copy()

    mean, scale = fit_standardizer(X_train)

    X_scaled = transform_features(
        X_train, mean, scale
    )

    assert X_scaled.shape == X_train.shape

    np.testing.assert_array_equal(
        X_train,
        original
    )

    assert np.all(np.isfinite(X_scaled))
