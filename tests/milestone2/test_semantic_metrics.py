
import math
import torch

from src.milestone2.semantic_metrics import (
    SemanticMetrics
)


# ============================================================
# 1. Perfect predictions
# ============================================================

def test_perfect_predictions():

    metrics = SemanticMetrics()

    targets = torch.tensor([
        [[0, 1, 2],
         [0, 1, 2]]
    ])

    predictions = targets.clone()

    metrics.update(predictions, targets)

    result = metrics.compute()

    assert result["mean_iou"] == 1.0

    assert result["pet_iou"] == 1.0

    assert result["background_iou"] == 1.0

    assert result["border_iou"] == 1.0

    assert result["pixel_accuracy"] == 1.0

    print("Perfect predictions: PASS")


# ============================================================
# 2. Completely incorrect predictions
# ============================================================

def test_wrong_predictions():

    metrics = SemanticMetrics()

    targets = torch.tensor([
        [[0, 1, 2]]
    ])

    predictions = torch.tensor([
        [[1, 2, 0]]
    ])

    metrics.update(predictions, targets)

    result = metrics.compute()

    assert result["mean_iou"] == 0.0

    assert result["pixel_accuracy"] == 0.0

    print("Completely incorrect predictions: PASS")


# ============================================================
# 3. Known confusion matrix and IoU
# ============================================================

def test_known_metrics():

    metrics = SemanticMetrics()

    targets = torch.tensor([
        [[0, 0, 0, 1],
         [1, 2, 2, 2]]
    ])

    predictions = torch.tensor([
        [[0, 0, 1, 1],
         [2, 0, 2, 2]]
    ])

    metrics.update(predictions, targets)

    expected_matrix = torch.tensor([

        [2, 1, 0],

        [0, 1, 1],

        [1, 0, 2]

    ])

    assert torch.equal(
        metrics.get_confusion_matrix(),
        expected_matrix
    )

    result = metrics.compute()

    assert math.isclose(
        result["pet_iou"],
        0.5,
        abs_tol=1e-8
    )

    assert math.isclose(
        result["background_iou"],
        1 / 3,
        abs_tol=1e-8
    )

    assert math.isclose(
        result["border_iou"],
        0.5,
        abs_tol=1e-8
    )

    assert math.isclose(
        result["mean_iou"],
        4 / 9,
        abs_tol=1e-8
    )

    assert math.isclose(
        result["pixel_accuracy"],
        5 / 8,
        abs_tol=1e-8
    )

    print("\nKnown confusion matrix:")

    print(metrics.get_confusion_matrix())

    print("\nCalculated metrics:")

    for name, value in result.items():

        print(f"{name}: {value:.6f}")

    print("Known IoU and pixel accuracy: PASS")


# ============================================================
# 4. Missing class
# ============================================================

def test_missing_class():

    metrics = SemanticMetrics()

    targets = torch.tensor([
        [[0, 0, 1, 1]]
    ])

    predictions = targets.clone()

    metrics.update(predictions, targets)

    result = metrics.compute()

    assert math.isnan(result["border_iou"])

    assert result["mean_iou"] == 1.0

    assert result["pixel_accuracy"] == 1.0

    print("Missing class handling: PASS")


# ============================================================
# 5. Empty pet mask
# ============================================================

def test_empty_pet_mask():

    metrics = SemanticMetrics()

    targets = torch.ones(
        1, 4, 4,
        dtype=torch.int64
    )

    predictions = targets.clone()

    metrics.update(predictions, targets)

    result = metrics.compute()

    assert math.isnan(result["pet_iou"])

    assert math.isnan(result["border_iou"])

    assert result["background_iou"] == 1.0

    assert result["mean_iou"] == 1.0

    assert result["pixel_accuracy"] == 1.0

    print("Empty pet mask handling: PASS")


# ============================================================
# 6. False positive on an absent class
# ============================================================

def test_absent_class_false_positive():

    metrics = SemanticMetrics()

    targets = torch.tensor([
        [[1, 1]]
    ])

    predictions = torch.tensor([
        [[0, 1]]
    ])

    metrics.update(predictions, targets)

    result = metrics.compute()

    assert result["pet_iou"] == 0.0

    assert result["background_iou"] == 0.5

    assert math.isnan(result["border_iou"])

    assert result["mean_iou"] == 0.25

    print("Absent class false positive: PASS")


# ============================================================
# 7. Verify logits input
# ============================================================

def test_logits():

    metrics = SemanticMetrics()

    targets = torch.tensor([
        [[0, 1],
         [2, 0]]
    ])

    logits = torch.nn.functional.one_hot(
        targets,
        num_classes=3
    ).permute(
        0, 3, 1, 2
    ).float()

    metrics.update(logits, targets)

    result = metrics.compute()

    assert result["mean_iou"] == 1.0

    print("Logits input handling: PASS")


# ============================================================
# 8. Batch accumulation
# ============================================================

def test_batch_accumulation():

    metrics = SemanticMetrics()

    targets = torch.tensor([
        [[0, 1, 2]]
    ])

    predictions = targets.clone()

    metrics.update(predictions, targets)

    metrics.update(predictions, targets)

    result = metrics.compute()

    assert result["total_pixels"] == 6

    assert result["mean_iou"] == 1.0

    assert torch.equal(
        metrics.get_confusion_matrix(),
        2 * torch.eye(3, dtype=torch.int64)
    )

    metrics.reset()

    assert metrics.get_confusion_matrix().sum().item() == 0

    print("Batch accumulation and reset: PASS")


# ============================================================
# 9. GPU metric verification
# ============================================================

def test_gpu():

    if not torch.cuda.is_available():

        print("GPU unavailable: SKIPPED")

        return

    metrics = SemanticMetrics(device="cuda")

    targets = torch.tensor(
        [[[0, 1, 2]]],
        device="cuda"
    )

    predictions = targets.clone()

    metrics.update(predictions, targets)

    result = metrics.compute()

    assert result["mean_iou"] == 1.0

    assert result["pixel_accuracy"] == 1.0

    print("GPU metric verification: PASS")


# ============================================================
# 10. Main
# ============================================================

def main():

    print("\n========================================")
    print("SEMANTIC METRICS VERIFICATION")
    print("========================================")

    test_perfect_predictions()

    test_wrong_predictions()

    test_known_metrics()

    test_missing_class()

    test_empty_pet_mask()

    test_absent_class_false_positive()

    test_logits()

    test_batch_accumulation()

    test_gpu()

    print("\n========================================")

    print("ALL SEMANTIC METRICS TESTS PASSED")

    print("========================================")


if __name__ == "__main__":

    main()
