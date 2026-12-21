
import torch

from src.milestone2.semantic_dataset import (
    NUM_SEGMENTATION_CLASSES
)


# ============================================================
# 1. Semantic segmentation metrics
# ============================================================

class SemanticMetrics:

    def __init__(
        self,
        num_classes=NUM_SEGMENTATION_CLASSES,
        device="cpu"
    ):

        self.num_classes = num_classes

        self.device = torch.device(device)

        self.reset()


    # ========================================================
    # 2. Reset confusion matrix
    # ========================================================

    def reset(self):

        self.confusion_matrix = torch.zeros(
            (
                self.num_classes,
                self.num_classes
            ),
            dtype=torch.int64,
            device=self.device
        )


    # ========================================================
    # 3. Update confusion matrix with one batch
    # ========================================================

    @torch.no_grad()
    def update(self, predictions, targets):

        # Convert logits to class predictions if necessary.

        if predictions.ndim == targets.ndim + 1:

            predictions = predictions.argmax(dim=1)

        if predictions.shape != targets.shape:

            raise ValueError(
                "Prediction and target shapes do not match."
            )

        predictions = predictions.detach().to(
            device=self.device,
            dtype=torch.int64
        ).reshape(-1)

        targets = targets.detach().to(
            device=self.device,
            dtype=torch.int64
        ).reshape(-1)

        if targets.numel() == 0:

            return

        if (
            targets.min().item() < 0
            or targets.max().item() >= self.num_classes
            or predictions.min().item() < 0
            or predictions.max().item() >= self.num_classes
        ):

            raise ValueError("Invalid segmentation labels.")

        # Rows = ground truth classes
        # Columns = predicted classes

        indices = (
            self.num_classes * targets
            + predictions
        )

        batch_matrix = torch.bincount(
            indices,
            minlength=self.num_classes ** 2
        ).reshape(
            self.num_classes,
            self.num_classes
        )

        self.confusion_matrix += batch_matrix


    # ========================================================
    # 4. Calculate final metrics
    # ========================================================

    def compute(self):

        matrix = (
            self.confusion_matrix
            .detach()
            .cpu()
            .double()
        )

        total_pixels = matrix.sum()

        if total_pixels.item() == 0:

            raise RuntimeError(
                "No pixels have been evaluated."
            )

        true_positive = matrix.diag()

        ground_truth_pixels = matrix.sum(dim=1)

        predicted_pixels = matrix.sum(dim=0)

        false_positive = (
            predicted_pixels - true_positive
        )

        false_negative = (
            ground_truth_pixels - true_positive
        )

        union = (
            true_positive
            + false_positive
            + false_negative
        )

        valid_classes = union > 0

        iou = torch.full(
            (self.num_classes,),
            float("nan"),
            dtype=torch.float64
        )

        iou[valid_classes] = (
            true_positive[valid_classes]
            / union[valid_classes]
        )

        mean_iou = iou[valid_classes].mean()

        pixel_accuracy = (
            true_positive.sum()
            / total_pixels
        )

        return {

            "mean_iou": mean_iou.item(),

            "pet_iou": iou[0].item(),

            "background_iou": iou[1].item(),

            "border_iou": iou[2].item(),

            "pixel_accuracy":
                pixel_accuracy.item(),

            "total_pixels":
                int(total_pixels.item())
        }


    # ========================================================
    # 5. Return confusion matrix
    # ========================================================

    def get_confusion_matrix(self):

        return (
            self.confusion_matrix
            .detach()
            .cpu()
            .clone()
        )
