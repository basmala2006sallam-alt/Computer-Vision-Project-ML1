
import math

import numpy as np
import torch

from pycocotools import mask as mask_utils

from src.milestone2.instance_dataset import (
    build_instance_target
)

from src.milestone2.instance_metrics import (
    InstanceMetrics,
    encode_binary_mask,
    xyxy_to_xywh,
    METRIC_NAMES
)


# ============================================================
# 1. Synthetic mask helper
# ============================================================

def create_mask(
    xmin=8,
    ymin=8,
    xmax=24,
    ymax=24,
    height=40,
    width=40
):

    mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    mask[ymin:ymax, xmin:xmax] = 1

    return mask


# ============================================================
# 2. Create synthetic model predictions
# ============================================================

def create_prediction(
    mask,
    score=0.99
):

    target = build_instance_target(
        mask,
        image_id=0
    )

    objects = len(target["labels"])

    return {

        "boxes": target["boxes"].clone(),

        "labels": target["labels"].clone(),

        "scores": torch.full(

            (objects,),

            score,

            dtype=torch.float32
        ),

        "masks": (

            target["masks"]
            .unsqueeze(1)
            .float()
        )
    }


# ============================================================
# 3. Helper for verifying results
# ============================================================

def assert_close(actual, expected):

    assert math.isclose(

        actual,

        expected,

        abs_tol=1e-6,

        rel_tol=0

    ), f"Expected {expected}, received {actual}"


def assert_all_ap(results, expected):

    for name in METRIC_NAMES:

        assert_close(
            results[name],
            expected
        )


# ============================================================
# 4. RLE and bounding box conversion
# ============================================================

def test_conversions():

    mask = create_mask()

    rle = encode_binary_mask(mask)

    decoded = mask_utils.decode(rle)

    assert np.array_equal(
        mask,
        decoded
    )

    assert float(
        mask_utils.area(rle)
    ) == 256

    assert xyxy_to_xywh(

        [8, 8, 24, 24]

    ) == [8.0, 8.0, 16.0, 16.0]

    print("RLE mask encoding: PASS")

    print("Bounding box conversion: PASS")


# ============================================================
# 5. Perfect predictions
# ============================================================

def test_perfect_prediction():

    mask = create_mask()

    target = build_instance_target(
        mask,
        image_id=0
    )

    prediction = create_prediction(mask)

    metrics = InstanceMetrics()

    metrics.update(
        [prediction],
        [target]
    )

    results = metrics.compute()

    assert_all_ap(
        results,
        1.0
    )

    assert results["number_of_images"] == 1

    assert results["number_of_gt_objects"] == 1

    print("Perfect prediction: PASS")


# ============================================================
# 6. Completely incorrect prediction
# ============================================================

def test_wrong_prediction():

    target_mask = create_mask()

    predicted_mask = create_mask(

        xmin=28,

        ymin=28,

        xmax=38,

        ymax=38
    )

    metrics = InstanceMetrics()

    metrics.update(

        [create_prediction(predicted_mask)],

        [build_instance_target(
            target_mask,
            image_id=0
        )]
    )

    results = metrics.compute()

    assert_all_ap(
        results,
        0.0
    )

    print("Completely incorrect prediction: PASS")


# ============================================================
# 7. Known IoU = 0.625
# ============================================================

def test_known_iou():

    target_mask = create_mask(

        xmin=8,
        ymin=8,
        xmax=24,
        ymax=24
    )

    predicted_mask = create_mask(

        xmin=8,
        ymin=8,
        xmax=18,
        ymax=24
    )

    intersection = np.logical_and(

        target_mask,

        predicted_mask

    ).sum()

    union = np.logical_or(

        target_mask,

        predicted_mask

    ).sum()

    assert_close(
        intersection / union,
        0.625
    )

    metrics = InstanceMetrics()

    metrics.update(

        [create_prediction(predicted_mask)],

        [build_instance_target(
            target_mask,
            image_id=0
        )]
    )

    results = metrics.compute()

    assert_close(
        results["box_ap50"],
        1.0
    )

    assert_close(
        results["mask_ap50"],
        1.0
    )

    assert_close(
        results["box_ap50_95"],
        0.3
    )

    assert_close(
        results["mask_ap50_95"],
        0.3
    )

    print("\nKnown IoU test:")

    for name in METRIC_NAMES:

        print(
            f"{name}: {results[name]:.6f}"
        )

    print("Known IoU and AP thresholds: PASS")


# ============================================================
# 8. No predictions
# ============================================================

def test_no_predictions():

    target_mask = create_mask()

    empty_mask = np.zeros(

        (40, 40),

        dtype=np.uint8
    )

    metrics = InstanceMetrics()

    metrics.update(

        [create_prediction(empty_mask)],

        [build_instance_target(
            target_mask,
            image_id=0
        )]
    )

    results = metrics.compute()

    assert_all_ap(
        results,
        0.0
    )

    assert results["number_of_predictions"] == 0

    print("No predictions handling: PASS")


# ============================================================
# 9. Empty ground truth and false positives
# ============================================================

def test_empty_target_false_positive():

    normal_mask = create_mask()

    empty_mask = np.zeros(

        (40, 40),

        dtype=np.uint8
    )

    normal_target = build_instance_target(

        normal_mask,

        image_id=0
    )

    empty_target = build_instance_target(

        empty_mask,

        image_id=1
    )

    correct_prediction = create_prediction(

        normal_mask,

        score=0.80
    )

    false_positive = create_prediction(

        normal_mask,

        score=0.99
    )

    metrics = InstanceMetrics()

    metrics.update(

        [
            correct_prediction,
            false_positive
        ],

        [
            normal_target,
            empty_target
        ]
    )

    results = metrics.compute()

    assert_all_ap(
        results,
        0.5
    )

    assert results["empty_gt_images"] == 1

    assert results["number_of_predictions"] == 2

    print("Empty target false-positive handling: PASS")


# ============================================================
# 10. Box AP and Mask AP independence
# ============================================================

def test_box_mask_independence():

    mask = create_mask()

    target = build_instance_target(

        mask,

        image_id=0
    )

    prediction = create_prediction(mask)

    # Correct box, completely incorrect mask.

    prediction["masks"].zero_()

    prediction["masks"][

        0, 0, 28:38, 28:38

    ] = 1.0

    metrics = InstanceMetrics()

    metrics.update(
        [prediction],
        [target]
    )

    results = metrics.compute()

    assert_close(
        results["box_ap50"],
        1.0
    )

    assert_close(
        results["box_ap50_95"],
        1.0
    )

    assert_close(
        results["mask_ap50"],
        0.0
    )

    assert_close(
        results["mask_ap50_95"],
        0.0
    )

    print("Box and mask AP independence: PASS")


# ============================================================
# 11. No ground truth objects in entire evaluation
# ============================================================

def test_all_empty():

    empty = np.zeros(

        (40, 40),

        dtype=np.uint8
    )

    metrics = InstanceMetrics()

    metrics.update(

        [create_prediction(empty)],

        [build_instance_target(
            empty,
            image_id=0
        )]
    )

    results = metrics.compute()

    for name in METRIC_NAMES:

        assert math.isnan(
            results[name]
        )

    print("Undefined AP with no ground truth: PASS")


# ============================================================
# 12. Batch accumulation and variable image dimensions
# ============================================================

def test_batch_accumulation():

    mask1 = create_mask()

    mask2 = create_mask(

        height=60,

        width=80
    )

    metrics = InstanceMetrics()

    metrics.update(

        [create_prediction(mask1)],

        [build_instance_target(
            mask1,
            image_id=0
        )]
    )

    metrics.update(

        [create_prediction(mask2)],

        [build_instance_target(
            mask2,
            image_id=1
        )]
    )

    results = metrics.compute()

    assert_all_ap(
        results,
        1.0
    )

    assert results["number_of_images"] == 2

    assert results["number_of_gt_objects"] == 2

    print("Batch accumulation: PASS")

    print("Variable-resolution evaluation: PASS")

    metrics.reset()

    assert len(metrics.images) == 0

    assert len(metrics.annotations) == 0

    assert len(metrics.box_predictions) == 0

    assert len(metrics.mask_predictions) == 0

    print("Metric reset: PASS")


# ============================================================
# 13. GPU prediction compatibility
# ============================================================

def test_gpu_predictions():

    if not torch.cuda.is_available():

        print("GPU compatibility: SKIPPED")

        return

    mask = create_mask()

    target = build_instance_target(

        mask,

        image_id=0
    )

    prediction = create_prediction(mask)

    prediction = {

        key: value.cuda()

        for key, value in prediction.items()
    }

    metrics = InstanceMetrics()

    metrics.update(
        [prediction],
        [target]
    )

    results = metrics.compute()

    assert_all_ap(
        results,
        1.0
    )

    print("GPU prediction compatibility: PASS")


# ============================================================
# 14. Duplicate image protection
# ============================================================

def test_duplicate_image():

    mask = create_mask()

    target = build_instance_target(

        mask,

        image_id=0
    )

    prediction = create_prediction(mask)

    metrics = InstanceMetrics()

    metrics.update(
        [prediction],
        [target]
    )

    try:

        metrics.update(
            [prediction],
            [target]
        )

    except ValueError:

        print("Duplicate image protection: PASS")

    else:

        raise AssertionError(
            "Duplicate image was not detected."
        )


# ============================================================
# 15. Main
# ============================================================

def main():

    print("\n========================================")

    print("INSTANCE SEGMENTATION METRICS VERIFICATION")

    print("========================================")

    test_conversions()

    test_perfect_prediction()

    test_wrong_prediction()

    test_known_iou()

    test_no_predictions()

    test_empty_target_false_positive()

    test_box_mask_independence()

    test_all_empty()

    test_batch_accumulation()

    test_gpu_predictions()

    test_duplicate_image()

    print("\n========================================")

    print("ALL INSTANCE METRICS TESTS PASSED")

    print("========================================")


if __name__ == "__main__":

    main()
