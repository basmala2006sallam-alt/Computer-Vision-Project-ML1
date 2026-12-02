import numpy as np


# ==================================================
# 1. ROW NORMALIZATION FOR COSINE DISTANCE
# ==================================================

def normalize_rows(X):

    norms = np.linalg.norm(
        X, axis=1, keepdims=True
    )

    return np.divide(
        X,
        norms,
        out=np.zeros_like(X),
        where=norms > 0
    )


# ==================================================
# 2. VECTORIZED K-NN CLASSIFIER
# ==================================================

def predict_knn(
    X_train,
    y_train,
    X_query,
    k=3,
    metric="euclidean",
    batch_size=32
):

    X_train = np.asarray(
        X_train, dtype=np.float64
    )

    X_query = np.asarray(
        X_query, dtype=np.float64
    )

    y_train = np.asarray(y_train)

    # Input validation
    if X_train.ndim != 2 or X_query.ndim != 2:
        raise ValueError("Expected 2D feature matrices")

    if len(X_train) == 0 or X_train.shape[1] == 0:
        raise ValueError("Empty TRAIN features")

    if X_train.shape[1] != X_query.shape[1]:
        raise ValueError("Feature dimension mismatch")

    if y_train.shape != (len(X_train),):
        raise ValueError("Label dimension mismatch")

    if not isinstance(k, (int, np.integer)):
        raise ValueError("K must be an integer")

    if not 1 <= k <= len(X_train):
        raise ValueError("Invalid K")

    if metric not in ("euclidean", "cosine"):
        raise ValueError("Unsupported distance metric")

    if not isinstance(batch_size, (int, np.integer)):
        raise ValueError("Invalid batch size")

    if batch_size < 1:
        raise ValueError("Invalid batch size")

    if not np.all(np.isfinite(X_train)):
        raise ValueError("Invalid TRAIN features")

    if not np.all(np.isfinite(X_query)):
        raise ValueError("Invalid query features")

    # Map arbitrary labels to integer class indices
    classes, encoded_labels = np.unique(
        y_train,
        return_inverse=True
    )

    # Prepare distance calculation
    if metric == "euclidean":

        train_norms = np.einsum(
            "ij,ij->i",
            X_train,
            X_train
        )

    else:

        normalized_train = normalize_rows(
            X_train
        )

    predictions = np.empty(
        len(X_query),
        dtype=y_train.dtype
    )

    # Process query images in batches
    for start in range(
        0, len(X_query), batch_size
    ):

        end = min(
            start + batch_size,
            len(X_query)
        )

        batch = X_query[start:end]

        # ------------------------------------------
        # Euclidean distance
        # ------------------------------------------

        if metric == "euclidean":

            query_norms = np.einsum(
                "ij,ij->i",
                batch,
                batch
            )

            distances = (
                query_norms[:, None]
                + train_norms[None, :]
                - 2.0 * (batch @ X_train.T)
            )

            # Remove negative floating-point roundoff
            np.maximum(
                distances,
                0.0,
                out=distances
            )

            # Squared distances are sufficient
            # for finding nearest neighbours.

        # ------------------------------------------
        # Cosine distance
        # ------------------------------------------

        else:

            normalized_query = normalize_rows(
                batch
            )

            similarity = (
                normalized_query
                @ normalized_train.T
            )

            similarity = np.clip(
                similarity,
                -1.0,
                1.0
            )

            distances = 1.0 - similarity

        # ------------------------------------------
        # Find K nearest neighbours
        # ------------------------------------------

        nearest_indices = np.argsort(
            distances,
            axis=1,
            kind="stable"
        )[:, :k]

        neighbour_labels = encoded_labels[
            nearest_indices
        ]

        # ------------------------------------------
        # Uniform majority voting
        # ------------------------------------------

        votes = np.zeros(
            (len(batch), len(classes)),
            dtype=np.int32
        )

        rows = np.arange(
            len(batch)
        )[:, None]

        np.add.at(
            votes,
            (rows, neighbour_labels),
            1
        )

        maximum_votes = votes.max(
            axis=1,
            keepdims=True
        )

        # Votes received by each neighbour's class
        neighbour_votes = votes[
            rows,
            neighbour_labels
        ]

        # Identify neighbours belonging to tied
        # or winning majority classes.
        winning_mask = (
            neighbour_votes == maximum_votes
        )

        # Neighbours are sorted by distance.
        # The first winning neighbour breaks ties.
        winning_positions = np.argmax(
            winning_mask,
            axis=1
        )

        winning_classes = neighbour_labels[
            np.arange(len(batch)),
            winning_positions
        ]

        predictions[start:end] = classes[
            winning_classes
        ]

    return predictions


# ==================================================
# 3. CONFUSION MATRIX
# ==================================================

def calculate_confusion_matrix(
    y_true,
    y_pred,
    labels=None
):

    y_true = np.asarray(y_true)

    y_pred = np.asarray(y_pred)

    if (
        y_true.ndim != 1
        or y_true.shape != y_pred.shape
        or len(y_true) == 0
    ):
        raise ValueError("Invalid label arrays")

    if labels is None:

        labels = np.unique(
            np.concatenate([
                y_true,
                y_pred
            ])
        )

    else:

        labels = np.asarray(labels)

    if (
        labels.ndim != 1
        or len(labels) == 0
        or len(np.unique(labels)) != len(labels)
    ):
        raise ValueError("Invalid class list")

    label_to_index = {
        label: index
        for index, label in enumerate(labels)
    }

    true_indices = np.array([
        label_to_index[label]
        for label in y_true
    ])

    predicted_indices = np.array([
        label_to_index[label]
        for label in y_pred
    ])

    matrix = np.zeros(
        (len(labels), len(labels)),
        dtype=np.int64
    )

    np.add.at(
        matrix,
        (true_indices, predicted_indices),
        1
    )

    return matrix


# ==================================================
# 4. ACCURACY AND MACRO-F1
# ==================================================

def calculate_classification_metrics(
    y_true,
    y_pred,
    labels=None
):

    matrix = calculate_confusion_matrix(
        y_true,
        y_pred,
        labels
    )

    tp = np.diag(matrix).astype(
        np.float64
    )

    fp = matrix.sum(axis=0) - tp

    fn = matrix.sum(axis=1) - tp

    denominator = 2 * tp + fp + fn

    f1_per_class = np.divide(
        2 * tp,
        denominator,
        out=np.zeros_like(tp),
        where=denominator > 0
    )

    accuracy = (
        tp.sum() / matrix.sum()
    )

    macro_f1 = f1_per_class.mean()

    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "correct_predictions": int(tp.sum())
    }
