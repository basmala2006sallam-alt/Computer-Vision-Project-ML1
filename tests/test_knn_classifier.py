import numpy as np
import pytest

from src.knn_classifier import (
    normalize_rows,
    predict_knn,
    calculate_confusion_matrix,
    calculate_classification_metrics
)


# ==================================================
# TEST 1: ROW NORMALIZATION
# ==================================================

def test_normalize_rows():

    X = np.array([
        [3.0, 4.0],
        [0.0, 0.0]
    ])

    result = normalize_rows(X)

    np.testing.assert_allclose(
        result,
        [[0.6, 0.8], [0.0, 0.0]]
    )


# ==================================================
# TEST 2: EUCLIDEAN DISTANCE
# ==================================================

def test_euclidean_prediction():

    X_train = np.array([
        [0.0, 0.0],
        [10.0, 10.0]
    ])

    y_train = np.array([1, 2])

    X_query = np.array([
        [1.0, 1.0],
        [9.0, 9.0]
    ])

    result = predict_knn(
        X_train,
        y_train,
        X_query,
        k=1,
        metric="euclidean"
    )

    np.testing.assert_array_equal(
        result,
        [1, 2]
    )


# ==================================================
# TEST 3: COSINE DISTANCE
# ==================================================

def test_cosine_prediction():

    X_train = np.array([
        [10.0, 0.0],
        [1.0, 1.0]
    ])

    y_train = np.array([1, 2])

    query = np.array([[1.0, 0.0]])

    result = predict_knn(
        X_train,
        y_train,
        query,
        k=1,
        metric="cosine"
    )

    np.testing.assert_array_equal(
        result,
        [1]
    )


# ==================================================
# TEST 4: MAJORITY VOTE
# ==================================================

def test_majority_vote():

    X_train = np.array([
        [0.0],
        [1.0],
        [2.0]
    ])

    y_train = np.array([1, 2, 2])

    result = predict_knn(
        X_train,
        y_train,
        np.array([[0.0]]),
        k=3
    )

    np.testing.assert_array_equal(
        result,
        [2]
    )


# ==================================================
# TEST 5: TIE BREAKING
# ==================================================

def test_majority_tie():

    X_train = np.arange(
        5, dtype=float
    ).reshape(-1, 1)

    y_train = np.array([
        9, 2, 3, 3, 2
    ])

    result = predict_knn(
        X_train,
        y_train,
        np.array([[0.0]]),
        k=5
    )

    # Classes 2 and 3 have two votes each.
    # Class 2 has the nearest neighbour
    # among the tied classes.

    np.testing.assert_array_equal(
        result,
        [2]
    )


# ==================================================
# TEST 6: EQUAL DISTANCES
# ==================================================

def test_equal_distances():

    X_train = np.array([
        [-1.0],
        [1.0]
    ])

    y_train = np.array([5, 7])

    result = predict_knn(
        X_train,
        y_train,
        np.array([[0.0]]),
        k=1
    )

    np.testing.assert_array_equal(
        result,
        [5]
    )


# ==================================================
# TEST 7: BATCH CONSISTENCY
# ==================================================

def test_batch_consistency():

    rng = np.random.default_rng(42)

    X_train = rng.normal(size=(50, 20))

    X_query = rng.normal(size=(17, 20))

    y_train = rng.integers(
        1, 5, size=50
    )

    for metric in (
        "euclidean",
        "cosine"
    ):

        result_a = predict_knn(
            X_train,
            y_train,
            X_query,
            k=5,
            metric=metric,
            batch_size=1
        )

        result_b = predict_knn(
            X_train,
            y_train,
            X_query,
            k=5,
            metric=metric,
            batch_size=8
        )

        np.testing.assert_array_equal(
            result_a,
            result_b
        )


# ==================================================
# TEST 8: INVALID K
# ==================================================

def test_invalid_k():

    X_train = np.zeros((3, 2))

    y_train = np.array([1, 2, 3])

    X_query = np.zeros((1, 2))

    with pytest.raises(ValueError):

        predict_knn(
            X_train,
            y_train,
            X_query,
            k=4
        )


# ==================================================
# TEST 9: CONFUSION MATRIX AND MACRO-F1
# ==================================================

def test_classification_metrics():

    y_true = np.array([
        1, 1, 2, 2
    ])

    y_pred = np.array([
        1, 2, 2, 2
    ])

    matrix = calculate_confusion_matrix(
        y_true,
        y_pred,
        labels=[1, 2]
    )

    np.testing.assert_array_equal(
        matrix,
        [[1, 1], [0, 2]]
    )

    metrics = calculate_classification_metrics(
        y_true,
        y_pred,
        labels=[1, 2]
    )

    assert np.isclose(
        metrics["accuracy"],
        0.75
    )

    expected_f1 = (
        2 / 3 + 4 / 5
    ) / 2

    assert np.isclose(
        metrics["macro_f1"],
        expected_f1
    )

    assert metrics["correct_predictions"] == 3
