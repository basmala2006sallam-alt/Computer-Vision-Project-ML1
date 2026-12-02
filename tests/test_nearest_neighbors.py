import numpy as np
import pytest

from src.nearest_neighbors import (
    euclidean_distances,
    predict_1nn,
    calculate_accuracy
)


# ==================================================
# TEST 1: EUCLIDEAN DISTANCE
# ==================================================

def test_euclidean_distances():

    X_train = np.array([
        [0, 0],
        [3, 4],
        [6, 8]
    ], dtype=float)

    query = np.array([0, 0])

    distances = euclidean_distances(
        X_train, query
    )

    np.testing.assert_allclose(
        distances,
        [0, 5, 10]
    )


# ==================================================
# TEST 2: KNOWN PREDICTIONS
# ==================================================

def test_1nn_known_predictions():

    X_train = np.array([
        [0, 0],
        [5, 5],
        [10, 10]
    ])

    y_train = np.array([1, 2, 3])

    X_query = np.array([
        [1, 1],
        [4, 4],
        [9, 9]
    ])

    predictions = predict_1nn(
        X_train,
        y_train,
        X_query
    )

    np.testing.assert_array_equal(
        predictions,
        [1, 2, 3]
    )


# ==================================================
# TEST 3: TIE HANDLING
# ==================================================

def test_1nn_equal_distances():

    X_train = np.array([
        [0, 0],
        [2, 0]
    ])

    y_train = np.array([5, 8])

    X_query = np.array([
        [1, 0]
    ])

    predictions = predict_1nn(
        X_train,
        y_train,
        X_query
    )

    # Select first nearest neighbour
    np.testing.assert_array_equal(
        predictions,
        [5]
    )


# ==================================================
# TEST 4: EXACT MATCH
# ==================================================

def test_1nn_exact_match():

    X_train = np.array([
        [0, 0],
        [5, 5],
        [10, 10]
    ])

    y_train = np.array([10, 20, 37])

    X_query = np.array([
        [5, 5]
    ])

    predictions = predict_1nn(
        X_train,
        y_train,
        X_query
    )

    np.testing.assert_array_equal(
        predictions,
        [20]
    )


# ==================================================
# TEST 5: ACCURACY
# ==================================================

def test_calculate_accuracy():

    y_true = np.array([
        1, 2, 3, 4, 5
    ])

    y_pred = np.array([
        1, 2, 8, 4, 5
    ])

    accuracy = calculate_accuracy(
        y_true,
        y_pred
    )

    assert np.isclose(
        accuracy,
        0.8
    )


# ==================================================
# TEST 6: FEATURE DIMENSION MISMATCH
# ==================================================

def test_invalid_feature_dimensions():

    X_train = np.zeros((3, 88))

    y_train = np.array([1, 2, 3])

    X_query = np.zeros((2, 64))

    with pytest.raises(ValueError):

        predict_1nn(
            X_train,
            y_train,
            X_query
        )


# ==================================================
# TEST 7: INVALID FEATURES
# ==================================================

def test_invalid_feature_values():

    X_train = np.array([
        [0, 0],
        [5, 5]
    ])

    y_train = np.array([1, 2])

    X_query = np.array([
        [np.nan, 1]
    ])

    with pytest.raises(ValueError):

        predict_1nn(
            X_train,
            y_train,
            X_query
        )
