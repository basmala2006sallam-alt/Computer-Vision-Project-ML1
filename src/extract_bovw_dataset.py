from pathlib import Path
from time import perf_counter

import json
import cv2
import sklearn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.bovw_features import (
    IMAGE_SIZE,
    SIFT_DIMENSION,
    MAX_TRAIN_DESCRIPTORS,
    VOCABULARY_SIZES,
    RANDOM_SEED,
    preprocess_sift_image,
    extract_sift_descriptors,
    sample_training_descriptors,
    build_vocabulary,
    extract_bovw_features,
    get_bovw_feature_names
)

from src.feature_scaling import (
    fit_standardizer,
    transform_features
)

from src.nearest_neighbors import (
    calculate_accuracy
)

from notebooks.handcrafted_diagnostics import (
    predict_1nn_fast
)


# ==================================================
# 1. PATHS
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = ROOT / "data" / "images"

SPLIT_DIR = ROOT / "splits"

HANDCRAFTED_DIR = (
    ROOT / "features" / "handcrafted_final"
)

BACKBONE_DIR = (
    ROOT / "features" / "backbone_final"
)

OUTPUT_DIR = (
    ROOT / "features" / "bovw_final"
)

RESULTS_DIR = (
    ROOT / "results" / "bovw_experiments"
)


# ==================================================
# 2. SAVE JSON
# ==================================================

def save_json(path, data):

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4
        )


# ==================================================
# 3. GET SAMPLES AND VERIFY SPLIT ALIGNMENT
# ==================================================

def get_split_samples(dataset, split):

    prefix = split.lower()

    indices = np.load(
        SPLIT_DIR / f"{prefix}_indices.npy"
    )

    samples = dataset.iloc[
        indices
    ].reset_index(drop=True)

    assert samples["split"].eq(split).all()

    labels = samples["class_id"].to_numpy(
        dtype=np.int32
    )

    # Verify order against Methods 1 and 2
    for folder in [
        HANDCRAFTED_DIR,
        BACKBONE_DIR
    ]:

        saved_samples = pd.read_csv(
            folder / f"{prefix}_samples.csv"
        )

        saved_labels = np.load(
            folder / f"y_{prefix}.npy"
        )

        np.testing.assert_array_equal(
            samples["filename"].to_numpy(),
            saved_samples["filename"].to_numpy()
        )

        np.testing.assert_array_equal(
            labels,
            saved_labels
        )

    print(f"{split} dataset alignment: PASSED")

    return samples, labels


# ==================================================
# 4. LOAD RGB IMAGE
# ==================================================

def load_rgb_image(filename):

    path = IMAGE_DIR / filename

    image = cv2.imread(str(path))

    if image is None:

        raise ValueError(
            f"Cannot read image: {path}"
        )

    return cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )


# ==================================================
# 5. EXTRACT ALL SIFT DESCRIPTORS
# ==================================================

def extract_sift_split(dataset, split):

    samples, labels = get_split_samples(
        dataset,
        split
    )

    sift = cv2.SIFT_create()

    descriptors_list = []

    preprocessing_time = 0.0

    sift_time = 0.0

    print("\n" + "=" * 60)

    print("SIFT EXTRACTION:", split)

    print("Number of images:", len(samples))

    print("=" * 60)

    for i, sample in samples.iterrows():

        # Image reading and preprocessing
        start = perf_counter()

        image = load_rgb_image(
            sample["filename"]
        )

        _, gray = preprocess_sift_image(
            image
        )

        preprocessing_time += (
            perf_counter() - start
        )

        # SIFT extraction
        start = perf_counter()

        _, descriptors = extract_sift_descriptors(
            gray,
            sift
        )

        sift_time += (
            perf_counter() - start
        )

        descriptors_list.append(
            descriptors
        )

        if (
            (i + 1) % 200 == 0
            or (i + 1) == len(samples)
        ):

            print(
                f"{i + 1}/{len(samples)} images processed",
                flush=True
            )

    counts = np.array([

        len(descriptors)

        for descriptors in descriptors_list

    ])

    statistics = {

        "split": split,

        "number_of_images":
            len(samples),

        "total_sift_descriptors":
            int(counts.sum()),

        "mean_descriptors_per_image":
            float(counts.mean()),

        "min_descriptors":
            int(counts.min()),

        "max_descriptors":
            int(counts.max()),

        "images_without_keypoints":
            int(np.sum(counts == 0)),

        "preprocessing_total_seconds":
            preprocessing_time,

        "sift_total_seconds":
            sift_time,

        "preprocessing_ms_per_image":
            1000 * preprocessing_time / len(samples),

        "sift_ms_per_image":
            1000 * sift_time / len(samples)
    }

    print("\n--- SIFT RESULTS ---")

    print("Total descriptors:", counts.sum())

    print(
        "Mean descriptors per image:",
        round(counts.mean(), 2)
    )

    print(
        "Images without keypoints:",
        np.sum(counts == 0)
    )

    return {

        "samples": samples,

        "labels": labels,

        "descriptors": descriptors_list,

        "statistics": statistics
    }


# ==================================================
# 6. ENCODE A SPLIT USING ONE VOCABULARY
# ==================================================

def encode_split(split_data, vocabulary):

    descriptors_list = split_data[
        "descriptors"
    ]

    matrix = np.empty(

        (len(descriptors_list), len(vocabulary)),

        dtype=np.float32
    )

    start = perf_counter()

    for i, descriptors in enumerate(
        descriptors_list
    ):

        matrix[i] = extract_bovw_features(
            descriptors,
            vocabulary
        )

    encoding_time = (
        perf_counter() - start
    )

    # Verify normalized histograms
    nonempty = np.array([

        len(descriptors) > 0

        for descriptors in descriptors_list
    ])

    np.testing.assert_allclose(
        matrix[nonempty].sum(axis=1),
        1.0,
        atol=1e-6
    )

    assert np.all(
        matrix[~nonempty] == 0
    )

    assert np.all(np.isfinite(matrix))

    assert np.all(matrix >= 0)

    return matrix, encoding_time


# ==================================================
# 7. SELECT BEST VOCABULARY SIZE ON VAL
# ==================================================

def select_vocabulary(train_data, val_data):

    print("\n" + "=" * 60)

    print("BUILDING TRAIN VISUAL VOCABULARIES")

    print("=" * 60)

    training_descriptors = (
        sample_training_descriptors(
            train_data["descriptors"]
        )
    )

    print(
        "Sampled TRAIN descriptors:",
        training_descriptors.shape
    )

    assert len(training_descriptors) <= (
        len(train_data["samples"])
        * MAX_TRAIN_DESCRIPTORS
    )

    results = []

    best = None

    for vocabulary_size in VOCABULARY_SIZES:

        print("\n" + "=" * 60)

        print(
            "Vocabulary size:",
            vocabulary_size
        )

        print("=" * 60)

        # Fit vocabulary using TRAIN descriptors only
        start = perf_counter()

        vocabulary = build_vocabulary(
            training_descriptors,
            vocabulary_size
        )

        vocabulary_time = (
            perf_counter() - start
        )

        print(
            "Vocabulary shape:",
            vocabulary.shape
        )

        print(
            "Vocabulary training time:",
            round(vocabulary_time, 4),
            "seconds"
        )

        # Encode TRAIN and VAL
        X_train, train_encoding_time = (
            encode_split(
                train_data,
                vocabulary
            )
        )

        X_val, val_encoding_time = (
            encode_split(
                val_data,
                vocabulary
            )
        )

        # Standardization using TRAIN only
        mean, scale = fit_standardizer(
            X_train
        )

        X_train_scaled = transform_features(
            X_train,
            mean,
            scale
        )

        X_val_scaled = transform_features(
            X_val,
            mean,
            scale
        )

        # 1-NN validation
        start = perf_counter()

        y_pred, _ = predict_1nn_fast(
            X_train_scaled,
            train_data["labels"],
            X_val_scaled
        )

        prediction_time = (
            perf_counter() - start
        )

        accuracy = calculate_accuracy(
            val_data["labels"],
            y_pred
        )

        correct = int(
            np.sum(
                val_data["labels"] == y_pred
            )
        )

        result = {

            "vocabulary_size":
                vocabulary_size,

            "number_of_features":
                vocabulary_size,

            "training_descriptors":
                len(training_descriptors),

            "correct_predictions":
                correct,

            "validation_accuracy_percent":
                float(100 * accuracy),

            "vocabulary_training_seconds":
                vocabulary_time,

            "train_encoding_seconds":
                train_encoding_time,

            "val_encoding_seconds":
                val_encoding_time,

            "prediction_total_seconds":
                prediction_time,

            "prediction_ms_per_image":
                1000 * prediction_time / len(X_val)
        }

        results.append(result)

        # Save candidate vocabulary and predictions
        np.save(
            RESULTS_DIR
            / f"vocabulary_{vocabulary_size}.npy",
            vocabulary
        )

        np.save(
            RESULTS_DIR
            / f"y_val_pred_{vocabulary_size}.npy",
            y_pred
        )

        pd.DataFrame(results).to_csv(
            RESULTS_DIR / "vocabulary_comparison.csv",
            index=False
        )

        print("TRAIN features:", X_train.shape)

        print("VAL features:", X_val.shape)

        print("Correct predictions:", correct)

        print(
            "VAL accuracy:",
            f"{100 * accuracy:.2f}%"
        )

        # Highest accuracy wins.
        # A tie retains the smaller vocabulary.
        if (
            best is None
            or correct > best["result"]["correct_predictions"]
        ):

            best = {

                "vocabulary": vocabulary,

                "X_train": X_train,

                "X_val": X_val,

                "result": result
            }

    print("\n--- VOCABULARY COMPARISON ---")

    table = pd.DataFrame(results)

    print(

        table[[
            "vocabulary_size",
            "correct_predictions",
            "validation_accuracy_percent",
            "vocabulary_training_seconds"
        ]].round(4).to_string(index=False)
    )

    print(
        "\nSelected vocabulary size:",
        best["result"]["vocabulary_size"]
    )

    print(
        "Best VAL accuracy:",
        f"{best['result']['validation_accuracy_percent']:.2f}%"
    )

    return best, table


# ==================================================
# 8. SAVE FINAL SPLIT
# ==================================================

def save_final_split(
    split,
    split_data,
    matrix,
    encoding_time
):

    prefix = split.lower()

    labels = split_data["labels"]

    samples = split_data["samples"]

    assert matrix.shape[0] == len(labels)

    assert matrix.dtype == np.float32

    assert np.all(np.isfinite(matrix))

    assert len(np.unique(labels)) == 37

    np.save(
        OUTPUT_DIR / f"X_{prefix}.npy",
        matrix
    )

    np.save(
        OUTPUT_DIR / f"y_{prefix}.npy",
        labels
    )

    samples[[
        "filename",
        "breed",
        "class_id"
    ]].to_csv(
        OUTPUT_DIR / f"{prefix}_samples.csv",
        index=False
    )

    statistics = split_data[
        "statistics"
    ].copy()

    statistics.update({

        "number_of_features":
            int(matrix.shape[1]),

        "encoding_total_seconds":
            encoding_time,

        "encoding_ms_per_image":
            1000 * encoding_time / len(matrix),

        "extraction_total_seconds":
            statistics["sift_total_seconds"]
            + encoding_time,

        "extraction_ms_per_image":
            1000 * (
                statistics["sift_total_seconds"]
                + encoding_time
            ) / len(matrix),

        "feature_matrix_bytes":
            int(matrix.nbytes)
    })

    print(f"\n--- {split} FINAL RESULTS ---")

    print("Feature matrix:", matrix.shape)

    print("Labels:", labels.shape)

    print("Classes:", len(np.unique(labels)))

    print(
        "Feature extraction time per image:",
        f"{statistics['extraction_ms_per_image']:.4f} ms"
    )

    print(
        "Memory:",
        f"{matrix.nbytes / 1024**2:.4f} MiB"
    )

    print(f"{split} verification: PASSED")

    return statistics


# ==================================================
# 9. FEATURE DICTIONARY
# ==================================================

def save_feature_dictionary(config):

    size = config["vocabulary_size"]

    names = get_bovw_feature_names(
        size
    )

    dictionary = [

        {

            "index": index,

            "name": name,

            "method":
                "Method 3 - Bag of Visual Words",

            "feature_set": "bovw",

            "computation":
                f"Relative frequency of visual word {index}; "
                "SIFT descriptors assigned to the nearest "
                "TRAIN-fitted centroid using Euclidean "
                "distance; L1-normalized histogram. "
                "Images without keypoints use a zero vector.",

            "preprocessing":
                config["preprocessing"],

            "resolution": [
                IMAGE_SIZE,
                IMAGE_SIZE
            ],

            "vocabulary_size": size,

            "vocabulary_file": "vocabulary.npy"
        }

        for index, name in enumerate(names)
    ]

    save_json(
        OUTPUT_DIR / "feature_dictionary.json",
        dictionary
    )

    print(
        "\nFeature dictionary entries:",
        len(dictionary)
    )


# ==================================================
# 10. VOCABULARY ACCURACY FIGURE
# ==================================================

def save_vocabulary_figure(table, best_size):

    fig, ax = plt.subplots(
        figsize=(8, 5),
        constrained_layout=True
    )

    sizes = table[
        "vocabulary_size"
    ].astype(str)

    values = table[
        "validation_accuracy_percent"
    ]

    colors = [

        "seagreen" if int(size) == best_size
        else "steelblue"

        for size in sizes
    ]

    bars = ax.bar(
        sizes,
        values,
        color=colors
    )

    ax.bar_label(
        bars,
        labels=[
            f"{value:.2f}%"
            for value in values
        ],
        padding=3
    )

    ax.set_xlabel("Vocabulary size")

    ax.set_ylabel("VAL accuracy (%)")

    ax.set_title(
        "BoVW Vocabulary Size Selection - 1-NN"
    )

    ax.set_ylim(
        0,
        max(5, values.max() * 1.2)
    )

    ax.grid(
        axis="y",
        alpha=0.2
    )

    path = (
        RESULTS_DIR
        / "vocabulary_accuracy_comparison.png"
    )

    fig.savefig(
        path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Figure saved to:", path)


# ==================================================
# 11. SIFT KEYPOINTS AND BOVW VISUALIZATION
# ==================================================

def save_sample_figure(train_data, vocabulary):

    samples = train_data["samples"]

    breeds = [
        "Abyssinian",
        "Bengal",
        "beagle"
    ]

    fig, axes = plt.subplots(
        3, 3,
        figsize=(16, 11),
        constrained_layout=True
    )

    for row, breed in enumerate(breeds):

        matches = samples[
            samples["breed"].str.lower()
            == breed.lower()
        ]

        sample = matches.iloc[0]

        index = matches.index[0]

        image = load_rgb_image(
            sample["filename"]
        )

        resized, gray = preprocess_sift_image(
            image
        )

        keypoints, _ = extract_sift_descriptors(
            gray
        )

        keypoint_image = cv2.drawKeypoints(
            resized,
            keypoints,
            None,
            color=(0, 255, 0),
            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
        )

        # Use the original cached descriptors
        descriptors = train_data[
            "descriptors"
        ][index]

        histogram = extract_bovw_features(
            descriptors,
            vocabulary
        )

        axes[row, 0].imshow(resized)

        axes[row, 0].set_title(breed)

        axes[row, 0].axis("off")

        axes[row, 1].imshow(keypoint_image)

        axes[row, 1].set_title(
            f"SIFT Keypoints: {len(keypoints)}"
        )

        axes[row, 1].axis("off")

        axes[row, 2].bar(
            np.arange(len(vocabulary)),
            histogram,
            width=1.0,
            color="steelblue"
        )

        axes[row, 2].set_title(
            "L1-normalized BoVW Histogram"
        )

        axes[row, 2].set_xlabel(
            "Visual word index"
        )

        axes[row, 2].set_ylabel(
            "Relative frequency"
        )

        axes[row, 2].set_xlim(
            -1,
            len(vocabulary)
        )

        print(
            sample["filename"],
            "- SIFT keypoints:",
            len(keypoints)
        )

    figures_dir = (
        ROOT / "results" / "figures"
    )

    figures_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    path = (
        figures_dir
        / "bovw_features_comparison.png"
    )

    fig.savefig(
        path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Figure saved to:", path)


# ==================================================
# 12. MAIN
# ==================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    marker = OUTPUT_DIR / "configuration.json"

    if marker.exists():

        marker.unlink()

    cv2.setRNGSeed(RANDOM_SEED)

    print("=" * 60)

    print("METHOD 3 - BAG OF VISUAL WORDS")

    print("=" * 60)

    print("OpenCV:", cv2.__version__)

    print("Scikit-learn:", sklearn.__version__)

    print("SIFT dimension:", SIFT_DIMENSION)

    print(
        "Candidate vocabulary sizes:",
        VOCABULARY_SIZES
    )

    dataset = pd.read_csv(
        SPLIT_DIR / "dataset_manifest.csv"
    )

    # ------------------------------------------
    # Extract TRAIN and VAL descriptors once
    # ------------------------------------------

    train_data = extract_sift_split(
        dataset,
        "TRAIN"
    )

    val_data = extract_sift_split(
        dataset,
        "VAL"
    )

    # ------------------------------------------
    # Select vocabulary using VAL
    # ------------------------------------------

    best, comparison = select_vocabulary(
        train_data,
        val_data
    )

    vocabulary = best["vocabulary"]

    best_result = best["result"]

    best_size = len(vocabulary)

    np.save(
        OUTPUT_DIR / "vocabulary.npy",
        vocabulary
    )

    # ------------------------------------------
    # Save selected TRAIN and VAL features
    # ------------------------------------------

    train_timing = save_final_split(
        "TRAIN",
        train_data,
        best["X_train"],
        best_result["train_encoding_seconds"]
    )

    val_timing = save_final_split(
        "VAL",
        val_data,
        best["X_val"],
        best_result["val_encoding_seconds"]
    )

    # ------------------------------------------
    # Save report figures
    # ------------------------------------------

    save_vocabulary_figure(
        comparison,
        best_size
    )

    save_sample_figure(
        train_data,
        vocabulary
    )

    # Release TRAIN/VAL descriptors from memory
    del train_data
    del val_data
    del best

    # ------------------------------------------
    # TEST extraction using FIXED vocabulary
    # ------------------------------------------

    test_data = extract_sift_split(
        dataset,
        "TEST"
    )

    X_test, test_encoding_time = encode_split(
        test_data,
        vocabulary
    )

    test_timing = save_final_split(
        "TEST",
        test_data,
        X_test,
        test_encoding_time
    )

    # ------------------------------------------
    # Save final configuration and metadata
    # ------------------------------------------

    config = {

        "method": "Bag of Visual Words",

        "local_descriptor": "OpenCV SIFT",

        "descriptor_dimension": SIFT_DIMENSION,

        "opencv_version": cv2.__version__,

        "sklearn_version": sklearn.__version__,

        "vocabulary_size": best_size,

        "candidate_vocabulary_sizes":
            list(VOCABULARY_SIZES),

        "vocabulary_algorithm":
            "MiniBatchKMeans",

        "vocabulary_fit_split": "TRAIN",

        "max_training_descriptors_per_image":
            MAX_TRAIN_DESCRIPTORS,

        "random_seed": RANDOM_SEED,

        "kmeans_batch_size": 4096,

        "kmeans_max_iter": 100,

        "kmeans_n_init": 3,

        "kmeans_initialization": "k-means++",

        "kmeans_max_no_improvement": 10,

        "word_assignment": "Euclidean",

        "histogram_normalization": "L1",

        "empty_image_policy":
            "zero histogram",

        "selection_metric":
            "VAL 1-NN Euclidean accuracy "
            "with TRAIN standardization",

        "validation_accuracy_percent":
            best_result["validation_accuracy_percent"],

        "vocabulary_training_seconds":
            best_result["vocabulary_training_seconds"],

        "preprocessing": {

            "input": "Original RGB image",

            "resize": [
                IMAGE_SIZE,
                IMAGE_SIZE
            ],

            "interpolation": "bilinear",

            "grayscale": True,

            "filter": "none",

            "contrast": "none"
        }
    }

    save_feature_dictionary(config)

    save_json(
        OUTPUT_DIR / "extraction_timing.json",
        [
            train_timing,
            val_timing,
            test_timing
        ]
    )

    save_json(
        RESULTS_DIR / "best_vocabulary.json",
        best_result
    )

    # Write configuration last
    save_json(
        marker,
        config
    )

    print("\n" + "=" * 60)

    print("BOVW FEATURE EXTRACTION COMPLETED")

    print("=" * 60)

    print("TRAIN: 2944 images")

    print("VAL: 736 images")

    print("TEST: 3669 images")

    print("Selected vocabulary size:", best_size)

    print("Features per image:", best_size)

    print(
        "Best VAL accuracy:",
        f"{config['validation_accuracy_percent']:.2f}%"
    )

    print("TEST classification: NOT PERFORMED")

    print("Results saved to:", OUTPUT_DIR)

    print("=" * 60)


if __name__ == "__main__":

    main()
