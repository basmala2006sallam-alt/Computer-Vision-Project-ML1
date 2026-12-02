import numpy as np

from dataclasses import dataclass

from src.preprocessing import (
    resize_bilinear,
    mean_filter,
    gaussian_filter,
    median_filter,
    contrast_stretching,
    histogram_equalization,
    intensity_normalization
)

from src.colour_features import (
    extract_colour_features,
    get_colour_feature_names
)

from src.lbp_features import (
    extract_lbp_features,
    get_lbp_feature_names
)

from src.glcm_features import (
    extract_glcm_features,
    get_glcm_feature_names
)

from src.hog_features import (
    extract_hog_and_pooled,
    get_hog_feature_names,
    get_pooled_hog_feature_names
)


# ==================================================
# 1. PREPROCESSING CONFIGURATION
# ==================================================

@dataclass(frozen=True)
class PreprocessingConfig:

    size: int = 128

    filter_type: str = "none"

    contrast_type: str = "none"

    normalize: bool = False

    def __post_init__(self):

        if self.size not in (128, 96, 64):
            raise ValueError("Unsupported image size")

        if self.filter_type not in (
            "none", "mean", "gaussian", "median"
        ):
            raise ValueError("Unsupported filter")

        if self.contrast_type not in (
            "none", "stretch", "equalization"
        ):
            raise ValueError("Unsupported contrast method")

        if not isinstance(self.normalize, bool):
            raise ValueError("Normalize must be Boolean")


# ==================================================
# 2. PREPROCESSING PIPELINE
# ==================================================

def preprocess_image(image, config):

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected RGB image")

    if image.dtype != np.uint8 or image.size == 0:
        raise ValueError("Expected non-empty uint8 image")

    # ------------------------------------------
    # Step 1: Resizing
    # ------------------------------------------

    processed = resize_bilinear(
        image,
        config.size,
        config.size
    )

    # ------------------------------------------
    # Step 2: Filtering
    # ------------------------------------------

    if config.filter_type == "mean":

        processed = mean_filter(
            processed,
            kernel_size=3
        )

    elif config.filter_type == "gaussian":

        processed = gaussian_filter(
            processed,
            kernel_size=3,
            sigma=1.0
        )

    elif config.filter_type == "median":

        processed = median_filter(
            processed,
            kernel_size=3
        )

    # ------------------------------------------
    # Step 3: Contrast enhancement
    # ------------------------------------------

    if config.contrast_type == "stretch":

        processed = contrast_stretching(
            processed
        )

    elif config.contrast_type == "equalization":

        processed = histogram_equalization(
            processed
        )

    # ------------------------------------------
    # Step 4: Intensity normalization
    # ------------------------------------------

    if config.normalize:

        processed = intensity_normalization(
            processed,
            target_mean=128.0,
            target_std=50.0
        )

    return processed


# ==================================================
# 3. EXTRACT ALL HANDCRAFTED DESCRIPTORS
# ==================================================

def extract_handcrafted_features(image):

    # Family A: Colour
    colour = extract_colour_features(
        image,
        bins=16
    )

    # Family B: Texture
    lbp = extract_lbp_features(
        image,
        radius=1,
        neighbours=8,
        grid_size=4
    )

    glcm = extract_glcm_features(
        image,
        levels=16,
        distances=(1, 2),
        angles=(0, 45, 90, 135)
    )

    # Family C: Gradients
    # Compute HOG and pooled HOG together
    hog, pooled_hog = extract_hog_and_pooled(
        image,
        cell_size=8,
        block_size=2,
        bins=9
    )

    # Keep each descriptor separately
    features = {
        "colour": colour,
        "lbp": lbp,
        "glcm": glcm,
        "hog": hog,
        "pooled_hog": pooled_hog
    }

    # Combine all handcrafted descriptors
    features["all_handcrafted"] = np.concatenate([
        colour,
        lbp,
        glcm,
        hog,
        pooled_hog
    ]).astype(np.float32)

    return features


# ==================================================
# 4. FEATURE NAMES
# ==================================================

def get_handcrafted_feature_names(size=128):

    names = {

        "colour": get_colour_feature_names(
            bins=16
        ),

        "lbp": get_lbp_feature_names(
            neighbours=8,
            grid_size=4
        ),

        "glcm": get_glcm_feature_names(
            distances=(1, 2),
            angles=(0, 45, 90, 135)
        ),

        "hog": get_hog_feature_names(
            image_shape=(size, size),
            cell_size=8,
            block_size=2,
            bins=9
        ),

        "pooled_hog": get_pooled_hog_feature_names(
            block_size=2,
            bins=9
        )
    }

    names["all_handcrafted"] = (
        names["colour"]
        + names["lbp"]
        + names["glcm"]
        + names["hog"]
        + names["pooled_hog"]
    )

    return names


# ==================================================
# 5. COMPLETE IMAGE PROCESSING PIPELINE
# ==================================================

def process_image(image, config):

    processed = preprocess_image(
        image,
        config
    )

    features = extract_handcrafted_features(
        processed
    )

    return processed, features
