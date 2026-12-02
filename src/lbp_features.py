import numpy as np
import cv2


# ==================================================
# 1. UNIFORM LBP MAPPING
# ==================================================

def uniform_lbp_codes(bits):

    neighbours = bits.shape[-1]

    # Count circular transitions between 0 and 1
    transitions = np.sum(
        bits != np.roll(bits, -1, axis=-1),
        axis=-1
    )

    # Count the number of ones
    ones = np.sum(bits, axis=-1)

    # Uniform patterns: number of ones
    # Non-uniform patterns: neighbours + 1
    codes = np.where(
        transitions <= 2,
        ones,
        neighbours + 1
    )

    return codes.astype(np.int32)


# ==================================================
# 2. CALCULATE LBP MAP
# ==================================================

def calculate_lbp_map(
    gray,
    radius=1,
    neighbours=8
):

    if gray.ndim != 2:
        raise ValueError("Expected grayscale image")

    if gray.dtype != np.uint8:
        raise ValueError("Expected uint8 image")

    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Radius must be positive")

    if not isinstance(neighbours, (int, np.integer)):
        raise ValueError("Neighbours must be an integer")

    if neighbours < 3:
        raise ValueError("At least 3 neighbours required")

    gray = gray.astype(np.float64)

    height, width = gray.shape

    margin = int(np.ceil(radius))

    valid_height = height - 2 * margin
    valid_width = width - 2 * margin

    if valid_height <= 0 or valid_width <= 0:
        raise ValueError("Image too small for radius")

    # Select valid center pixels
    center = gray[
        margin:margin + valid_height,
        margin:margin + valid_width
    ]

    binary_patterns = []

    # Sample P neighbours on a circle
    for p in range(neighbours):

        angle = 2 * np.pi * p / neighbours

        dx = round(radius * np.cos(angle), 12)
        dy = round(-radius * np.sin(angle), 12)

        # Surrounding integer coordinates
        x0 = int(np.floor(dx))
        x1 = int(np.ceil(dx))

        y0 = int(np.floor(dy))
        y1 = int(np.ceil(dy))

        wx = dx - x0
        wy = dy - y0

        # Four surrounding pixel values
        q00 = gray[
            margin + y0:margin + y0 + valid_height,
            margin + x0:margin + x0 + valid_width
        ]

        q01 = gray[
            margin + y0:margin + y0 + valid_height,
            margin + x1:margin + x1 + valid_width
        ]

        q10 = gray[
            margin + y1:margin + y1 + valid_height,
            margin + x0:margin + x0 + valid_width
        ]

        q11 = gray[
            margin + y1:margin + y1 + valid_height,
            margin + x1:margin + x1 + valid_width
        ]

        # Bilinear interpolation
        top = q00 + wx * (q01 - q00)

        bottom = q10 + wx * (q11 - q10)

        neighbour = top + wy * (bottom - top)

        # Binary comparison
        # Tolerance handles floating-point roundoff
        bit = neighbour >= center - 1e-9

        binary_patterns.append(bit)

    # Store all neighbour comparisons
    bits = np.stack(
        binary_patterns,
        axis=-1
    )

    # Convert binary patterns to uniform codes
    lbp_map = uniform_lbp_codes(bits)

    return lbp_map


# ==================================================
# 3. NORMALIZED LBP HISTOGRAM
# ==================================================

def lbp_histogram(lbp_map, neighbours=8):

    bins = neighbours + 2

    values = lbp_map.ravel()

    if values.size == 0:
        raise ValueError("Empty LBP region")

    if np.any(values < 0) or np.any(values >= bins):
        raise ValueError("Invalid LBP code")

    # Count the occurrence of each LBP code
    histogram = np.bincount(
        values,
        minlength=bins
    ).astype(np.float64)

    # L1 normalization
    histogram /= values.size

    return histogram


# ==================================================
# 4. FULL IMAGE AND GRID HISTOGRAMS
# ==================================================

def describe_lbp_map(
    lbp_map,
    neighbours=8,
    grid_size=4
):

    if lbp_map.ndim != 2:
        raise ValueError("Expected a 2D LBP map")

    if grid_size < 1:
        raise ValueError("Invalid grid size")

    if min(lbp_map.shape) < grid_size:
        raise ValueError("LBP map too small for grid")

    # Global histogram
    features = [
        lbp_histogram(lbp_map, neighbours)
    ]

    # Split LBP map into grid rows
    row_regions = np.array_split(
        lbp_map,
        grid_size,
        axis=0
    )

    # Calculate histogram of each cell
    for row_region in row_regions:

        cells = np.array_split(
            row_region,
            grid_size,
            axis=1
        )

        for cell in cells:

            features.append(
                lbp_histogram(cell, neighbours)
            )

    return np.concatenate(features).astype(np.float32)


# ==================================================
# 5. COMPLETE LBP FEATURE EXTRACTION
# ==================================================

def extract_lbp_features(
    image,
    radius=1,
    neighbours=8,
    grid_size=4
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

    # Calculate LBP map
    lbp_map = calculate_lbp_map(
        gray,
        radius,
        neighbours
    )

    # Extract global and grid histograms
    return describe_lbp_map(
        lbp_map,
        neighbours,
        grid_size
    )


# ==================================================
# 6. FEATURE NAMES
# ==================================================

def get_lbp_feature_names(
    neighbours=8,
    grid_size=4
):

    bins = neighbours + 2

    names = []

    # Global histogram names
    for b in range(bins):

        names.append(
            f"lbp_global_bin_{b:02d}"
        )

    # Grid histogram names
    for row in range(grid_size):

        for col in range(grid_size):

            for b in range(bins):

                names.append(
                    f"lbp_r{row}_c{col}_bin_{b:02d}"
                )

    return names
