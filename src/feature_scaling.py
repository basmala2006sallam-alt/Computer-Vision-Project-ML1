from pathlib import Path

import numpy as np


# ==================================================
# 1. FIT STANDARDIZATION PARAMETERS
# ==================================================

def fit_standardizer(X_train):

    X_train = np.asarray(
        X_train, dtype=np.float64
    )

    if X_train.ndim != 2 or X_train.size == 0:
        raise ValueError("Expected a non-empty 2D matrix")

    if not np.all(np.isfinite(X_train)):
        raise ValueError("Invalid training features")

    # Calculate mean of each feature
    mean = np.mean(X_train, axis=0)

    # Calculate standard deviation of each feature
    centered = X_train - mean

    std = np.sqrt(
        np.mean(centered ** 2, axis=0)
    )

    # Avoid division by zero for constant features
    scale = std.copy()

    scale[std == 0] = 1.0

    return mean, scale


# ==================================================
# 2. APPLY STANDARDIZATION
# ==================================================

def transform_features(X, mean, scale):

    X = np.asarray(X, dtype=np.float64)

    mean = np.asarray(mean, dtype=np.float64)

    scale = np.asarray(scale, dtype=np.float64)

    if X.ndim != 2:
        raise ValueError("Expected a 2D matrix")

    if mean.shape != (X.shape[1],):
        raise ValueError("Mean dimension mismatch")

    if scale.shape != (X.shape[1],):
        raise ValueError("Scale dimension mismatch")

    if not np.all(np.isfinite(X)):
        raise ValueError("Invalid feature values")

    if not np.all(np.isfinite(mean)):
        raise ValueError("Invalid mean values")

    if not np.all(np.isfinite(scale)) or np.any(scale <= 0):
        raise ValueError("Invalid scale values")

    # Standardization equation
    X_scaled = (X - mean) / scale

    return X_scaled


# ==================================================
# 3. BASELINE DATASET DEMO
# ==================================================

def main():

    ROOT = Path(__file__).resolve().parent.parent

    FEATURE_DIR = (
        ROOT / "features" / "colour_baseline"
    )

    # Load extracted feature matrices
    X_train = np.load(
        FEATURE_DIR / "X_train.npy"
    )

    X_val = np.load(
        FEATURE_DIR / "X_val.npy"
    )

    print("=" * 55)
    print("FEATURE STANDARDIZATION")
    print("=" * 55)

    print("Original TRAIN shape:", X_train.shape)
    print("Original VAL shape:", X_val.shape)

    # Fit using TRAIN only
    mean, scale = fit_standardizer(X_train)

    # Transform TRAIN and VAL
    # using the SAME parameters
    X_train_scaled = transform_features(
        X_train, mean, scale
    )

    X_val_scaled = transform_features(
        X_val, mean, scale
    )

    # Calculate statistics for verification
    train_mean_before = np.mean(
        X_train, axis=0, dtype=np.float64
    )

    train_std_before = np.std(
        X_train, axis=0, dtype=np.float64
    )

    train_mean_after = np.mean(
        X_train_scaled, axis=0
    )

    train_std_after = np.std(
        X_train_scaled, axis=0
    )

    # Identify non-constant features
    non_constant = train_std_before > 0

    constant_count = np.sum(
        ~non_constant
    )

    # Verify output
    assert X_train_scaled.shape == X_train.shape
    assert X_val_scaled.shape == X_val.shape

    assert np.all(np.isfinite(X_train_scaled))
    assert np.all(np.isfinite(X_val_scaled))

    assert np.allclose(
        train_mean_after, 0.0, atol=1e-6
    )

    assert np.allclose(
        train_std_after[non_constant],
        1.0,
        atol=1e-6
    )

    assert np.allclose(
        train_std_after[~non_constant],
        0.0,
        atol=1e-6
    )

    # Display first eight feature statistics
    print("\n--- BEFORE STANDARDIZATION ---")

    print(
        "TRAIN means:",
        np.round(train_mean_before[:8], 4)
    )

    print(
        "TRAIN stds:",
        np.round(train_std_before[:8], 4)
    )

    print("\n--- AFTER STANDARDIZATION ---")

    print(
        "TRAIN means:",
        np.round(train_mean_after[:8], 4)
    )

    print(
        "TRAIN stds:",
        np.round(train_std_after[:8], 4)
    )

    print("\n--- FINAL RESULTS ---")

    print("Scaled TRAIN shape:", X_train_scaled.shape)
    print("Scaled VAL shape:", X_val_scaled.shape)

    print("Scaler mean shape:", mean.shape)
    print("Scaler scale shape:", scale.shape)

    print("Constant features:", constant_count)

    print(
        "All features are finite:",
        np.all(np.isfinite(X_train_scaled))
        and np.all(np.isfinite(X_val_scaled))
    )

    # Save standardized features
    np.save(
        FEATURE_DIR / "X_train_scaled.npy",
        X_train_scaled
    )

    np.save(
        FEATURE_DIR / "X_val_scaled.npy",
        X_val_scaled
    )

    # Save TRAIN standardization parameters
    np.save(
        FEATURE_DIR / "scaler_mean.npy",
        mean
    )

    np.save(
        FEATURE_DIR / "scaler_scale.npy",
        scale
    )

    print("\n" + "=" * 55)
    print("FEATURE STANDARDIZATION COMPLETED")
    print("Results saved to:", FEATURE_DIR)
    print("=" * 55)


if __name__ == "__main__":

    main()
