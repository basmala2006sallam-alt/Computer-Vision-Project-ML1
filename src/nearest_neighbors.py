import numpy as np


# ==================================================
# 1. EUCLIDEAN DISTANCE
# ==================================================

def euclidean_distances(X_train, query):

    # Calculate differences
    differences = X_train - query

    # Square and sum differences
    squared_distances = np.sum(
        differences ** 2,
        axis=1
    )

    # Calculate Euclidean distances
    distances = np.sqrt(squared_distances)

    return distances


# ==================================================
# 2. 1-NEAREST NEIGHBOUR CLASSIFIER
# ==================================================

def predict_1nn(X_train, y_train, X_query):

    X_train = np.asarray(
        X_train, dtype=np.float64
    )

    X_query = np.asarray(
        X_query, dtype=np.float64
    )

    y_train = np.asarray(y_train)

    # Validate dimensions
    if X_train.ndim != 2 or X_query.ndim != 2:
        raise ValueError("Expected 2D feature matrices")

    if X_train.size == 0 or X_query.size == 0:
        raise ValueError("Empty feature matrix")

    if X_train.shape[1] != X_query.shape[1]:
        raise ValueError("Feature count mismatch")

    if y_train.shape != (X_train.shape[0],):
        raise ValueError("Training label count mismatch")

    if not np.all(np.isfinite(X_train)):
        raise ValueError("Invalid training features")

    if not np.all(np.isfinite(X_query)):
        raise ValueError("Invalid query features")

    # Allocate predictions
    predictions = np.empty(
        X_query.shape[0],
        dtype=y_train.dtype
    )

    # Loop over query images only
    for i, query in enumerate(X_query):

        # Calculate distances to all TRAIN images
        distances = euclidean_distances(
            X_train,
            query
        )

        # Find nearest training image
        nearest_index = np.argmin(distances)

        # Assign its class label
        predictions[i] = y_train[nearest_index]

    return predictions


# ==================================================
# 3. CLASSIFICATION ACCURACY
# ==================================================

def calculate_accuracy(y_true, y_pred):

    y_true = np.asarray(y_true)

    y_pred = np.asarray(y_pred)

    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("Expected 1D label arrays")

    if y_true.shape != y_pred.shape:
        raise ValueError("Label shape mismatch")

    if y_true.size == 0:
        raise ValueError("Empty label array")

    correct_predictions = np.sum(
        y_true == y_pred
    )

    accuracy = (
        correct_predictions / y_true.size
    )

    return float(accuracy)
