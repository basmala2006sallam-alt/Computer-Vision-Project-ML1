import numpy as np

from src.bovw_features import (
    preprocess_sift_image,
    extract_sift_descriptors,
    sample_training_descriptors,
    assign_visual_words,
    extract_bovw_features,
    get_bovw_feature_names
)


def create_vocabulary():

    return np.array([
        np.zeros(128),
        np.ones(128) * 10,
        np.ones(128) * 20
    ], dtype=np.float32)


# ==================================================
# TEST 1: PREPROCESSING
# ==================================================

def test_sift_preprocessing():

    image = np.zeros(
        (100, 150, 3),
        dtype=np.uint8
    )

    resized, gray = preprocess_sift_image(image)

    assert resized.shape == (224, 224, 3)

    assert gray.shape == (224, 224)

    assert gray.dtype == np.uint8


# ==================================================
# TEST 2: EMPTY KEYPOINTS
# ==================================================

def test_constant_image():

    gray = np.full(
        (224, 224),
        100,
        dtype=np.uint8
    )

    keypoints, descriptors = (
        extract_sift_descriptors(gray)
    )

    assert len(keypoints) == 0

    assert descriptors.shape == (0, 128)


# ==================================================
# TEST 3: TRAIN SAMPLING LIMIT
# ==================================================

def test_training_subsample():

    descriptors = [

        np.ones((150, 128), dtype=np.float32),

        np.ones((50, 128), dtype=np.float32),

        np.empty((0, 128), dtype=np.float32)
    ]

    result = sample_training_descriptors(
        descriptors,
        max_per_image=100
    )

    assert result.shape == (150, 128)


# ==================================================
# TEST 4: NEAREST VISUAL WORD
# ==================================================

def test_nearest_word():

    vocabulary = create_vocabulary()

    descriptors = np.array([

        np.ones(128),

        np.ones(128) * 9,

        np.ones(128) * 19

    ], dtype=np.float32)

    words = assign_visual_words(
        descriptors,
        vocabulary
    )

    np.testing.assert_array_equal(
        words,
        [0, 1, 2]
    )


# ==================================================
# TEST 5: KNOWN HISTOGRAM
# ==================================================

def test_bovw_histogram():

    vocabulary = create_vocabulary()

    descriptors = vocabulary[
        [0, 1, 1, 2]
    ]

    histogram = extract_bovw_features(
        descriptors,
        vocabulary
    )

    np.testing.assert_allclose(
        histogram,
        [0.25, 0.5, 0.25]
    )

    assert np.isclose(
        histogram.sum(), 1.0
    )


# ==================================================
# TEST 6: EMPTY HISTOGRAM
# ==================================================

def test_empty_histogram():

    vocabulary = create_vocabulary()

    descriptors = np.empty(
        (0, 128),
        dtype=np.float32
    )

    histogram = extract_bovw_features(
        descriptors,
        vocabulary
    )

    np.testing.assert_array_equal(
        histogram,
        [0, 0, 0]
    )

    assert np.all(np.isfinite(histogram))


# ==================================================
# TEST 7: FEATURE NAMES
# ==================================================

def test_feature_names():

    for size in (100, 200, 500):

        names = get_bovw_feature_names(size)

        assert len(names) == size

        assert len(set(names)) == size
