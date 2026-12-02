from pathlib import Path
from time import perf_counter

import argparse
import json
import platform

import cv2
import numpy as np
import pandas as pd

import torch
import torchvision

from src.backbone_features import (
    MODEL_NAME,
    WEIGHTS,
    FEATURE_COUNT,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    get_device,
    load_backbone,
    create_backbone_transform,
    preprocess_backbone_image,
    extract_backbone_batch,
    get_backbone_feature_names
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

OUTPUT_DIR = (
    ROOT / "features" / "backbone_final"
)


# ==================================================
# 2. GET SAMPLES IN ORIGINAL SPLIT ORDER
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

    # Verify alignment with Method 1
    handcrafted_samples = pd.read_csv(
        HANDCRAFTED_DIR / f"{prefix}_samples.csv"
    )

    handcrafted_labels = np.load(
        HANDCRAFTED_DIR / f"y_{prefix}.npy"
    )

    np.testing.assert_array_equal(
        samples["filename"].to_numpy(),
        handcrafted_samples["filename"].to_numpy()
    )

    np.testing.assert_array_equal(
        samples["class_id"].to_numpy(),
        handcrafted_labels
    )

    return samples


# ==================================================
# 3. READ AND PREPROCESS ONE IMAGE
# ==================================================

def load_image_tensor(filename, transform):

    path = IMAGE_DIR / filename

    image_bgr = cv2.imread(str(path))

    if image_bgr is None:

        raise ValueError(
            f"Cannot read image: {path}"
        )

    image_rgb = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2RGB
    )

    return preprocess_backbone_image(
        image_rgb,
        transform
    )


# ==================================================
# 4. DEMO ON THREE TRAIN IMAGES
# ==================================================

def run_demo(
    dataset,
    model,
    transform,
    device
):

    train_data = get_split_samples(
        dataset,
        "TRAIN"
    )

    breeds = [
        "Abyssinian",
        "Bengal",
        "beagle"
    ]

    tensors = []

    for breed in breeds:

        matches = train_data[
            train_data["breed"].str.lower()
            == breed.lower()
        ]

        sample = matches.iloc[0]

        tensor = load_image_tensor(
            sample["filename"],
            transform
        )

        print("\nImage:", sample["filename"])

        print("Breed:", sample["breed"])

        print("Input tensor:", tuple(tensor.shape))

        tensors.append(tensor)

    batch = torch.stack(tensors)

    features = extract_backbone_batch(
        model,
        batch,
        device
    )

    assert features.shape == (
        3, FEATURE_COUNT
    )

    assert not model.training

    assert all(
        not parameter.requires_grad
        for parameter in model.parameters()
    )

    print("\n--- DEMO RESULTS ---")

    print("Batch shape:", tuple(batch.shape))

    print("Feature matrix:", features.shape)

    print("Feature dtype:", features.dtype)

    print(
        "All finite:",
        np.isfinite(features).all()
    )

    print(
        "First image, first 10 features:",
        np.round(features[0, :10], 4)
    )

    print(
        "Different images produce different vectors:",
        not np.allclose(features[0], features[1])
    )

    print("Frozen backbone: PASSED")

    print("BACKBONE DEMO COMPLETED")


# ==================================================
# 5. EXTRACT ONE DATASET SPLIT
# ==================================================

def extract_split(
    dataset,
    split,
    model,
    transform,
    device,
    batch_size
):

    prefix = split.lower()

    samples = get_split_samples(
        dataset,
        split
    )

    labels = samples["class_id"].to_numpy(
        dtype=np.int32
    )

    n_images = len(samples)

    matrix_path = (
        OUTPUT_DIR / f"X_{prefix}.npy"
    )

    label_path = (
        OUTPUT_DIR / f"y_{prefix}.npy"
    )

    sample_path = (
        OUTPUT_DIR / f"{prefix}_samples.csv"
    )

    timing_path = (
        OUTPUT_DIR / f"{prefix}_timing.json"
    )

    # Reuse a completed split
    if all(
        path.is_file()
        for path in [
            matrix_path,
            label_path,
            sample_path,
            timing_path
        ]
    ):

        saved_matrix = np.load(matrix_path)

        saved_labels = np.load(label_path)

        saved_samples = pd.read_csv(
            sample_path
        )

        assert saved_matrix.shape == (
            n_images,
            FEATURE_COUNT
        )

        assert saved_matrix.dtype == np.float32

        assert np.all(np.isfinite(saved_matrix))

        np.testing.assert_array_equal(
            saved_labels,
            labels
        )

        np.testing.assert_array_equal(
            saved_samples["filename"].to_numpy(),
            samples["filename"].to_numpy()
        )

        print(
            f"\nReusing completed {split} features."
        )

        with open(
            timing_path,
            encoding="utf-8"
        ) as file:

            return json.load(file)

    # Allocate output feature matrix
    matrix = np.empty(
        (n_images, FEATURE_COUNT),
        dtype=np.float32
    )

    preprocessing_time = 0.0

    extraction_time = 0.0

    total_start = perf_counter()

    print("\n" + "=" * 60)

    print("Processing:", split)

    print("Images:", n_images)

    print("Device:", device)

    print("Batch size:", batch_size)

    print("=" * 60)

    # ------------------------------------------
    # Process images in batches
    # ------------------------------------------

    next_progress = 100

    for start in range(
        0, n_images, batch_size
    ):

        end = min(
            start + batch_size,
            n_images
        )

        filenames = samples.iloc[
            start:end
        ]["filename"]

        # Image decoding and preprocessing
        timer = perf_counter()

        tensors = [

            load_image_tensor(
                filename,
                transform
            )

            for filename in filenames
        ]

        batch = torch.stack(tensors)

        preprocessing_time += (
            perf_counter() - timer
        )

        # Frozen model inference
        if device.type == "cuda":

            torch.cuda.synchronize()

        timer = perf_counter()

        features = extract_backbone_batch(
            model,
            batch,
            device
        )

        if device.type == "cuda":

            torch.cuda.synchronize()

        extraction_time += (
            perf_counter() - timer
        )

        # Store embeddings in original image order
        matrix[start:end] = features

        if end >= next_progress or end == n_images:

            print(
                f"{end}/{n_images} images processed",
                flush=True
            )

            next_progress = (
                (end // 100 + 1) * 100
            )

    total_time = perf_counter() - total_start

    # ------------------------------------------
    # Verify features
    # ------------------------------------------

    assert matrix.shape == (
        n_images, FEATURE_COUNT
    )

    assert np.all(np.isfinite(matrix))

    assert len(np.unique(labels)) == 37

    # ------------------------------------------
    # Save raw features and labels
    # ------------------------------------------

    np.save(matrix_path, matrix)

    np.save(label_path, labels)

    samples[
        ["filename", "breed", "class_id"]
    ].to_csv(
        sample_path,
        index=False
    )

    timing = {

        "split": split,

        "number_of_images": n_images,

        "number_of_features": FEATURE_COUNT,

        "device": str(device),

        "batch_size": batch_size,

        "preprocessing_total_seconds":
            preprocessing_time,

        "extraction_total_seconds":
            extraction_time,

        "total_wall_seconds":
            total_time,

        "preprocessing_ms_per_image":
            1000 * preprocessing_time / n_images,

        "extraction_ms_per_image":
            1000 * extraction_time / n_images,

        "feature_matrix_bytes":
            int(matrix.nbytes)
    }

    # Written last as split completion marker
    with open(
        timing_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(timing, file, indent=4)

    print("\n--- RESULTS ---")

    print("Feature matrix:", matrix.shape)

    print("Labels:", labels.shape)

    print("Classes:", len(np.unique(labels)))

    print(
        "Preprocessing time/image:",
        f"{timing['preprocessing_ms_per_image']:.4f} ms"
    )

    print(
        "Extraction time/image:",
        f"{timing['extraction_ms_per_image']:.4f} ms"
    )

    print(
        "Feature matrix memory:",
        f"{matrix.nbytes / 1024**2:.4f} MiB"
    )

    print(f"{split} verification: PASSED")

    return timing


# ==================================================
# 6. SAVE FEATURE DICTIONARY
# ==================================================

def save_feature_dictionary(config):

    names = get_backbone_feature_names()

    dictionary = []

    for index, name in enumerate(names):

        dictionary.append({

            "index": index,

            "name": name,

            "method":
                "Method 2 - Transformer Backbone",

            "feature_set": "backbone",

            "computation":
                f"Component {index} of the final "
                "ViT-B/16 CLS token embedding "
                "before the classification head.",

            "model": MODEL_NAME,

            "weights": WEIGHTS.name,

            "preprocessing":
                config["preprocessing"],

            "resolution": [
                IMAGE_SIZE,
                IMAGE_SIZE
            ]
        })

    with open(
        OUTPUT_DIR / "feature_dictionary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            dictionary,
            file,
            indent=4
        )

    print("Feature dictionary entries:", len(dictionary))


# ==================================================
# 7. MAIN
# ==================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--demo",
        action="store_true"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=None
    )

    args = parser.parse_args()

    device = get_device()

    batch_size = args.batch_size

    if batch_size is None:

        batch_size = (
            8 if device.type == "cuda" else 4
        )

    if batch_size < 1:

        raise ValueError(
            "Batch size must be positive"
        )

    print("=" * 60)

    print("PRETRAINED TRANSFORMER BACKBONE")

    print("=" * 60)

    print("Model:", MODEL_NAME)

    print("Weights:", WEIGHTS.name)

    print("PyTorch:", torch.__version__)

    print("Torchvision:", torchvision.__version__)

    print("Device:", device)

    if device.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    print("\nLoading pretrained model...")

    model = load_backbone(device)

    transform = create_backbone_transform()

    dataset = pd.read_csv(
        SPLIT_DIR / "dataset_manifest.csv"
    )

    # ------------------------------------------
    # Run smoke test only
    # ------------------------------------------

    if args.demo:

        run_demo(
            dataset,
            model,
            transform,
            device
        )

        return

    # ------------------------------------------
    # Record reproducible configuration
    # ------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    config = {

        "model": MODEL_NAME,

        "weights": WEIGHTS.name,

        "weights_url": WEIGHTS.url,

        "feature_count": FEATURE_COUNT,

        "frozen": True,

        "classification_head_removed": True,

        "torch_version": str(torch.__version__),

        "torchvision_version":
            str(torchvision.__version__),

        "preprocessing": {

            "input": "original RGB image",

            "resize": [IMAGE_SIZE, IMAGE_SIZE],

            "interpolation": "bilinear",

            "antialias": True,

            "pixel_scaling": "[0, 1]",

            "mean": IMAGENET_MEAN,

            "std": IMAGENET_STD
        }
    }

    configuration_path = (
        OUTPUT_DIR / "configuration.json"
    )

    # Prevent mixing embeddings from different settings
    if configuration_path.exists():

        with open(
            configuration_path,
            encoding="utf-8"
        ) as file:

            old_config = json.load(file)

        if old_config != config:

            raise ValueError(
                "Saved backbone configuration differs. "
                "Use a new output directory."
            )

    else:

        with open(
            configuration_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(config, file, indent=4)

    # ------------------------------------------
    # Extract TRAIN, VAL and TEST
    # ------------------------------------------

    timings = []

    for split in ["TRAIN", "VAL", "TEST"]:

        timing = extract_split(
            dataset,
            split,
            model,
            transform,
            device,
            batch_size
        )

        timings.append(timing)

    save_feature_dictionary(config)

    with open(
        OUTPUT_DIR / "extraction_timing.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(timings, file, indent=4)

    hardware = {

        "system": platform.platform(),

        "processor": platform.processor(),

        "device": str(device),

        "cpu_threads": torch.get_num_threads(),

        "gpu": (
            torch.cuda.get_device_name(0)
            if device.type == "cuda"
            else None
        )
    }

    with open(
        OUTPUT_DIR / "hardware.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(hardware, file, indent=4)

    print("\n" + "=" * 60)

    print("BACKBONE FEATURE EXTRACTION COMPLETED")

    print("TRAIN: 2944 images")

    print("VAL: 736 images")

    print("TEST: 3669 images")

    print("Features per image:", FEATURE_COUNT)

    print("TEST classification: NOT PERFORMED")

    print("Results saved to:", OUTPUT_DIR)

    print("=" * 60)


if __name__ == "__main__":

    main()
