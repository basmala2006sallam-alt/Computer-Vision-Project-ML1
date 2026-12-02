import numpy as np
import cv2


# ==================================================
# 1. IMAGE GRADIENTS
# ==================================================

def calculate_gradients(gray):

    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("Expected uint8 grayscale image")

    if gray.size == 0:
        raise ValueError("Empty image")

    gray = gray.astype(np.float64)

    # Replicate border pixels
    padded = np.pad(
        gray,
        ((1, 1), (1, 1)),
        mode="edge"
    )

    # Horizontal gradient
    gx = (
        padded[1:-1, 2:]
        - padded[1:-1, :-2]
    )

    # Vertical gradient
    gy = (
        padded[2:, 1:-1]
        - padded[:-2, 1:-1]
    )

    # Gradient magnitude
    magnitude = np.sqrt(
        gx ** 2 + gy ** 2
    )

    # Unsigned gradient orientation: [0, 180)
    orientation = np.mod(
        np.degrees(np.arctan2(gy, gx)),
        180.0
    )

    return magnitude, orientation


# ==================================================
# 2. CELL ORIENTATION HISTOGRAMS
# ==================================================

def calculate_cell_histograms(
    magnitude,
    orientation,
    cell_size=8,
    bins=9
):

    if magnitude.ndim != 2:
        raise ValueError("Expected 2D magnitude")

    if magnitude.shape != orientation.shape:
        raise ValueError("Gradient shape mismatch")

    if cell_size < 1 or bins < 2:
        raise ValueError("Invalid HOG settings")

    height, width = magnitude.shape

    cells_y = height // cell_size
    cells_x = width // cell_size

    if cells_y == 0 or cells_x == 0:
        raise ValueError("Image too small for cells")

    # Keep complete cells only
    valid_height = cells_y * cell_size
    valid_width = cells_x * cell_size

    magnitude = magnitude[
        :valid_height,
        :valid_width
    ]

    orientation = orientation[
        :valid_height,
        :valid_width
    ]

    # Orientation-bin width
    bin_width = 180.0 / bins

    # Continuous bin position
    bin_position = (
        np.mod(orientation, 180.0)
        / bin_width
    )

    lower = np.floor(
        bin_position
    ).astype(np.int32)

    upper = (lower + 1) % bins

    fraction = bin_position - lower

    lower = lower % bins

    # Distribute magnitude between adjacent bins
    lower_weight = magnitude * (1.0 - fraction)

    upper_weight = magnitude * fraction

    # Identify the cell of each pixel
    cell_rows = (
        np.arange(valid_height) // cell_size
    )

    cell_cols = (
        np.arange(valid_width) // cell_size
    )

    cell_ids = (
        cell_rows[:, None] * cells_x
        + cell_cols[None, :]
    )

    # Combined cell and orientation indices
    lower_indices = (
        cell_ids * bins + lower
    ).ravel()

    upper_indices = (
        cell_ids * bins + upper
    ).ravel()

    # Accumulate weighted orientation votes
    histograms = np.bincount(
        lower_indices,
        weights=lower_weight.ravel(),
        minlength=cells_y * cells_x * bins
    )

    histograms += np.bincount(
        upper_indices,
        weights=upper_weight.ravel(),
        minlength=cells_y * cells_x * bins
    )

    return histograms.reshape(
        cells_y,
        cells_x,
        bins
    )


# ==================================================
# 3. BLOCK NORMALIZATION (L2-HYS)
# ==================================================

def normalize_hog_block(
    block,
    epsilon=1e-6,
    clip_value=0.2
):

    vector = np.asarray(
        block, dtype=np.float64
    ).ravel()

    # First L2 normalization
    vector = vector / np.sqrt(
        np.sum(vector ** 2)
        + epsilon ** 2
    )

    # Limit large components
    vector = np.minimum(
        vector,
        clip_value
    )

    # Second L2 normalization
    vector = vector / np.sqrt(
        np.sum(vector ** 2)
        + epsilon ** 2
    )

    return vector


# ==================================================
# 4. OVERLAPPING BLOCKS
# ==================================================

def calculate_hog_blocks(
    cell_histograms,
    block_size=2
):

    if cell_histograms.ndim != 3:
        raise ValueError("Expected 3D cell histograms")

    if block_size < 1:
        raise ValueError("Invalid block size")

    cells_y, cells_x, bins = (
        cell_histograms.shape
    )

    blocks_y = cells_y - block_size + 1

    blocks_x = cells_x - block_size + 1

    if blocks_y <= 0 or blocks_x <= 0:
        raise ValueError("Not enough cells for blocks")

    block_length = (
        block_size ** 2 * bins
    )

    blocks = np.zeros(
        (blocks_y, blocks_x, block_length),
        dtype=np.float64
    )

    # Block stride = one cell
    for row in range(blocks_y):

        for col in range(blocks_x):

            block = cell_histograms[
                row:row + block_size,
                col:col + block_size,
                :
            ]

            blocks[row, col] = (
                normalize_hog_block(block)
            )

    return blocks


# ==================================================
# 5. SHARED HOG COMPUTATION
# ==================================================

def compute_hog(
    image,
    cell_size=8,
    block_size=2,
    bins=9
):

    if image.dtype != np.uint8 or image.size == 0:
        raise ValueError("Expected non-empty uint8 image")

    # Convert RGB to grayscale
    if image.ndim == 3 and image.shape[2] == 3:

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2GRAY
        )

    elif image.ndim == 2:

        gray = image

    else:

        raise ValueError("Expected RGB or grayscale image")

    # Calculate gradients
    magnitude, orientation = (
        calculate_gradients(gray)
    )

    # Calculate cell histograms
    cell_histograms = calculate_cell_histograms(
        magnitude,
        orientation,
        cell_size,
        bins
    )

    # Calculate normalized blocks
    blocks = calculate_hog_blocks(
        cell_histograms,
        block_size
    )

    return magnitude, orientation, cell_histograms, blocks


# ==================================================
# 6. FULL HOG FEATURE VECTOR
# ==================================================

def extract_hog_features(
    image,
    cell_size=8,
    block_size=2,
    bins=9
):

    _, _, _, blocks = compute_hog(
        image,
        cell_size,
        block_size,
        bins
    )

    return blocks.ravel().astype(np.float32)


# ==================================================
# 7. POOLED HOG FEATURE VECTOR
# ==================================================

def pool_hog_blocks(blocks):

    if blocks.ndim != 3 or blocks.size == 0:
        raise ValueError("Expected non-empty HOG blocks")

    # Average each feature over all block positions
    pooled = np.mean(
        blocks,
        axis=(0, 1)
    )

    return pooled.astype(np.float32)


def extract_pooled_hog_features(
    image,
    cell_size=8,
    block_size=2,
    bins=9
):

    _, _, _, blocks = compute_hog(
        image,
        cell_size,
        block_size,
        bins
    )

    return pool_hog_blocks(blocks)


# ==================================================
# 8. EXTRACT BOTH DESCRIPTORS EFFICIENTLY
# ==================================================

def extract_hog_and_pooled(
    image,
    cell_size=8,
    block_size=2,
    bins=9
):

    _, _, _, blocks = compute_hog(
        image,
        cell_size,
        block_size,
        bins
    )

    hog = blocks.ravel().astype(np.float32)

    pooled = pool_hog_blocks(blocks)

    return hog, pooled


# ==================================================
# 9. FEATURE NAMES
# ==================================================

def get_hog_feature_names(
    image_shape=(128, 128),
    cell_size=8,
    block_size=2,
    bins=9
):

    height, width = image_shape[:2]

    blocks_y = height // cell_size - block_size + 1

    blocks_x = width // cell_size - block_size + 1

    names = []

    for br in range(blocks_y):

        for bc in range(blocks_x):

            for cr in range(block_size):

                for cc in range(block_size):

                    for b in range(bins):

                        names.append(
                            f"hog_br{br}_bc{bc}"
                            f"_cr{cr}_cc{cc}_bin{b:02d}"
                        )

    return names


def get_pooled_hog_feature_names(
    block_size=2,
    bins=9
):

    names = []

    for cr in range(block_size):

        for cc in range(block_size):

            for b in range(bins):

                names.append(
                    f"pooled_hog_cr{cr}_cc{cc}_bin{b:02d}"
                )

    return names
