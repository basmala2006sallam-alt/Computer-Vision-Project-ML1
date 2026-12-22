import math

import numpy as np
import torch

from src.milestone2.segmentation_comparison import (
    calculate_iou,
    resize_binary_mask,
    combine_instance_masks,
    get_instance_ground_truth
)


# ============================================================
# 1. Perfect IoU
# ============================================================

def test_perfect_iou():

    mask = np.array([
        [1, 0],
        [1, 1]
    ], dtype=bool)

    intersection, union, iou = (
        calculate_iou(mask, mask)
    )

    assert intersection == 3

    assert union == 3

    assert iou == 1.0


# ============================================================
# 2. Known IoU
# ============================================================

def test_known_iou():

    target = np.array([
        [1, 1],
        [1, 0]
    ])

    prediction = np.array([
        [1, 0],
        [1, 1]
    ])

    intersection, union, iou = (
        calculate_iou(
            prediction,
            target
        )
    )

    assert intersection == 2

    assert union == 4

    assert iou == 0.5


# ============================================================
# 3. Completely incorrect prediction
# ============================================================

def test_zero_iou():

    target = np.array([
        [1, 0],
        [0, 0]
    ])

    prediction = np.array([
        [0, 1],
        [0, 0]
    ])

    intersection, union, iou = (
        calculate_iou(
            prediction,
            target
        )
    )

    assert intersection == 0

    assert union == 2

    assert iou == 0.0


# ============================================================
# 4. Empty masks
# ============================================================

def test_empty_masks():

    empty = np.zeros(
        (4, 4),
        dtype=bool
    )

    intersection, union, iou = (
        calculate_iou(
            empty,
            empty
        )
    )

    assert intersection == 0

    assert union == 0

    assert math.isnan(iou)


# ============================================================
# 5. Empty ground truth and false positive
# ============================================================

def test_empty_ground_truth_false_positive():

    target = np.zeros(
        (4, 4),
        dtype=bool
    )

    prediction = target.copy()

    prediction[0, 0] = True

    _, _, iou = calculate_iou(
        prediction,
        target
    )

    assert iou == 0.0


# ============================================================
# 6. Binary resizing
# ============================================================

def test_binary_resize():

    mask = np.array([
        [1, 0],
        [0, 1]
    ], dtype=np.uint8)

    resized = resize_binary_mask(mask)

    assert resized.shape == (
        256,
        256
    )

    assert resized.dtype == bool

    assert resized.sum() == 32768


# ============================================================
# 7. Instance mask union
# ============================================================

def test_instance_union():

    prediction = {
        "labels": torch.tensor([1, 1, 1]),
        "scores": torch.tensor(
            [0.9, 0.8, 0.2]
        ),
        "masks": torch.tensor([
            [[[1., 0.],
              [0., 0.]]],

            [[[0., 1.],
              [0., 0.]]],

            [[[0., 0.],
              [1., 1.]]]
        ])
    }

    combined, retained = (
        combine_instance_masks(
            prediction,
            (2, 2)
        )
    )

    expected = np.array([
        [1, 1],
        [0, 0]
    ], dtype=bool)

    assert retained == 2

    assert np.array_equal(
        combined,
        expected
    )


# ============================================================
# 8. No detections
# ============================================================

def test_no_detections():

    prediction = {
        "labels": torch.empty(
            0,
            dtype=torch.int64
        ),
        "scores": torch.empty(0),
        "masks": torch.empty(
            (0, 1, 4, 4)
        )
    }

    combined, retained = (
        combine_instance_masks(
            prediction,
            (4, 4)
        )
    )

    assert retained == 0

    assert combined.sum() == 0


# ============================================================
# 9. Ground truth construction
# ============================================================

def test_ground_truth_union():

    target = {
        "labels": torch.tensor([1]),
        "masks": torch.tensor([
            [[1, 0],
             [1, 0]]
        ], dtype=torch.uint8)
    }

    mask = get_instance_ground_truth(
        target,
        (2, 2)
    )

    assert mask.sum() == 2


# ============================================================
# 10. Run tests
# ============================================================

def main():

    print("=" * 55)

    print(
        "SEGMENTATION COMPARISON UNIT TESTS"
    )

    print("=" * 55)

    tests = [
        test_perfect_iou,
        test_known_iou,
        test_zero_iou,
        test_empty_masks,
        test_empty_ground_truth_false_positive,
        test_binary_resize,
        test_instance_union,
        test_no_detections,
        test_ground_truth_union
    ]

    for test in tests:

        test()

        print(
            f"{test.__name__}: PASS"
        )

    print("\n" + "=" * 55)

    print(
        "ALL SEGMENTATION COMPARISON TESTS PASSED"
    )

    print("=" * 55)


if __name__ == "__main__":

    main()
