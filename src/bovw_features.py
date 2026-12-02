import cv2
import numpy as np

from sklearn.cluster import MiniBatchKMeans


IMAGE_SIZE = 224

SIFT_DIMENSION = 128

MAX_TRAIN_DESCRIPTORS = 100

VOCABULARY_SIZES = (100, 200, 500)

RANDOM_SEED = 42


# ==================================================
# 1. IMAGE PREPROCESSING
# ==================================================

def preprocess_sift_image(image):

    if (
        image.ndim != 3
        or image.shape[2] != 3
        or image.dtype != np.uint8
        or image.size == 0
    ):
        raise ValueError("Expected non-empty uint8 RGB image")

    resized = cv2.resize(
        image,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_LINEAR
    )

    gray = cv2.cvtColor(
        resized,
        cv2.COLOR_RGB2GRAY
    )

    return resized, gray


# ==================================================
# 2. SIFT KEYPOINTS AND DESCRIPTORS
# ==================================================

def extract_sift_descriptors(gray, sift=None):

    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("Expected uint8 grayscale image")

    if sift is None:

        sift = cv2.SIFT_create()

    keypoints, descriptors = sift.detectAndCompute(
        gray, None
    )

    if descriptors is None:

        descriptors = np.empty(
            (0, SIFT_DIMENSION),
            dtype=np.float32
        )

    descriptors = descriptors.astype(
        np.float32
    )

    assert descriptors.shape == (
        len(keypoints),
        SIFT_DIMENSION
    )

    assert np.all(np.isfinite(descriptors))

    return keypoints, descriptors


# ==================================================
# 3. SUBSAMPLE TRAIN DESCRIPTORS
# ==================================================

def sample_training_descriptors(
    descriptor_list,
    max_per_image=MAX_TRAIN_DESCRIPTORS,
    seed=RANDOM_SEED
):

    if max_per_image < 1 or max_per_image > 200:
        raise ValueError("Invalid descriptor limit")

    rng = np.random.default_rng(seed)

    sampled = []

    for descriptors in descriptor_list:

        if len(descriptors) == 0:

            continue

        if len(descriptors) > max_per_image:

            indices = rng.choice(
                len(descriptors),
                size=max_per_image,
                replace=False
            )

            sampled.append(
                descriptors[indices]
            )

        else:

            sampled.append(descriptors)

    if not sampled:

        raise ValueError("No TRAIN descriptors found")

    return np.concatenate(
        sampled,
        axis=0
    ).astype(np.float32)


# ==================================================
# 4. BUILD VISUAL VOCABULARY
# ==================================================

def build_vocabulary(
    training_descriptors,
    vocabulary_size,
    seed=RANDOM_SEED
):

    if len(training_descriptors) < vocabulary_size:
        raise ValueError("Not enough TRAIN descriptors")

    model = MiniBatchKMeans(
        n_clusters=vocabulary_size,
        init="k-means++",
        batch_size=4096,
        max_iter=100,
        max_no_improvement=10,
        n_init=3,
        random_state=seed,
        compute_labels=False
    )

    model.fit(training_descriptors)

    centers = np.ascontiguousarray(
        model.cluster_centers_,
        dtype=np.float32
    )

    assert centers.shape == (
        vocabulary_size,
        SIFT_DIMENSION
    )

    assert np.all(np.isfinite(centers))

    return centers


# ==================================================
# 5. ASSIGN DESCRIPTORS TO NEAREST VISUAL WORD
# ==================================================

def assign_visual_words(descriptors, vocabulary):

    descriptors = np.ascontiguousarray(
        descriptors,
        dtype=np.float32
    )

    vocabulary = np.ascontiguousarray(
        vocabulary,
        dtype=np.float32
    )

    if (
        descriptors.ndim != 2
        or vocabulary.ndim != 2
        or descriptors.shape[1] != SIFT_DIMENSION
        or vocabulary.shape[1] != SIFT_DIMENSION
        or len(vocabulary) == 0
    ):

        raise ValueError("Invalid descriptor dimensions")

    if len(descriptors) == 0:

        return np.empty(0, dtype=np.int32)

    # Exhaustive nearest-centroid matching
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    matches = matcher.match(
        descriptors,
        vocabulary
    )

    words = np.empty(
        len(descriptors),
        dtype=np.int32
    )

    assert len(matches) == len(descriptors)

    for match in matches:

        words[match.queryIdx] = match.trainIdx

    return words


# ==================================================
# 6. CREATE L1-NORMALIZED BOVW HISTOGRAM
# ==================================================

def extract_bovw_features(descriptors, vocabulary):

    vocabulary_size = len(vocabulary)

    words = assign_visual_words(
        descriptors,
        vocabulary
    )

    histogram = np.bincount(
        words,
        minlength=vocabulary_size
    ).astype(np.float32)

    total = histogram.sum()

    if total > 0:

        histogram /= total

    return histogram


# ==================================================
# 7. FEATURE NAMES
# ==================================================

def get_bovw_feature_names(vocabulary_size):

    return [

        f"bovw_word_{i:03d}"

        for i in range(vocabulary_size)
    ]
