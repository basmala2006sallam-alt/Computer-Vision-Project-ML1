
import time

from collections import OrderedDict

import torch

from torchvision.models.detection.transform import (
    resize_boxes
)

from torchvision.models.detection.roi_heads import (
    paste_masks_in_image
)

from src.milestone2.instance_metrics import (
    InstanceMetrics,
    METRIC_NAMES
)


# ============================================================
# 1. Generate original-resolution masks only when needed.
#
# Compatible with the existing InstanceMetrics implementation.
# ============================================================

class OriginalMaskReader:

    def __init__(self, roi_masks, boxes, image_size):

        self.roi_masks = roi_masks

        self.boxes = boxes

        self.height, self.width = image_size

        self.shape = (

            len(boxes),

            1,

            self.height,

            self.width
        )

    def __getitem__(self, key):

        index, channel = key

        if channel != 0:

            raise IndexError("Invalid mask channel.")

        mask = paste_masks_in_image(

            self.roi_masks[index:index + 1].float(),

            self.boxes[index:index + 1].float(),

            (self.height, self.width)
        )

        return mask[0, 0]


# ============================================================
# 2. Memory-efficient Mask R-CNN inference
# ============================================================

@torch.inference_mode()
def predict_instance(
    model,
    image,
    device,
    use_amp=True
):

    if model.training:

        raise RuntimeError(
            "Model must be in evaluation mode."
        )

    original_size = tuple(
        image.shape[-2:]
    )

    image = image.to(
        device,
        non_blocking=True
    )

    with torch.autocast(

        device_type=device.type,

        dtype=torch.float16,

        enabled=use_amp
    ):

        transformed, _ = model.transform(

            [image],

            None
        )

        features = model.backbone(

            transformed.tensors
        )

        if isinstance(features, torch.Tensor):

            features = OrderedDict([
                ("0", features)
            ])

        proposals, _ = model.rpn(

            transformed,

            features,

            None
        )

        detections, _ = model.roi_heads(

            features,

            proposals,

            transformed.image_sizes,

            None
        )

    prediction = detections[0]

    boxes = resize_boxes(

        prediction["boxes"],

        transformed.image_sizes[0],

        original_size
    )

    # Generate masks individually instead of allocating
    # a full N x H x W prediction tensor on the GPU.

    masks = OriginalMaskReader(

        roi_masks=prediction["masks"],

        boxes=boxes,

        image_size=original_size
    )

    return {

        "boxes": boxes,

        "labels": prediction["labels"],

        "scores": prediction["scores"],

        "masks": masks
    }


# ============================================================
# 3. Evaluate an entire split using COCO AP
# ============================================================

@torch.inference_mode()
def evaluate_instance(
    model,
    loader,
    device,
    use_amp=True,
    verbose=False
):

    model.eval()

    metrics = InstanceMetrics(

        mask_threshold=0.5
    )

    processed_images = 0

    expected_images = len(loader.dataset)

    if device.type == "cuda":

        torch.cuda.synchronize()

    start = time.perf_counter()

    for images, targets in loader:

        for image, target in zip(images, targets):

            prediction = predict_instance(

                model=model,

                image=image,

                device=device,

                use_amp=use_amp
            )

            # Keep targets on CPU for COCO evaluation.
            # Each predicted mask is encoded individually.

            metrics.update(

                [prediction],

                [target]
            )

            processed_images += 1

            del prediction

            if verbose and (

                processed_images % 100 == 0

                or processed_images == expected_images
            ):

                print(

                    f"VAL evaluated: "
                    f"{processed_images}/{expected_images}",

                    flush=True
                )

    assert processed_images == expected_images

    results = metrics.compute()

    if device.type == "cuda":

        torch.cuda.synchronize()

    results["val_time_s"] = (

        time.perf_counter() - start
    )

    assert results["number_of_images"] == (
        expected_images
    )

    for name in METRIC_NAMES:

        value = results[name]

        if not 0.0 <= value <= 1.0:

            raise RuntimeError(

                f"Invalid evaluation metric: "
                f"{name} = {value}"
            )

    return results
