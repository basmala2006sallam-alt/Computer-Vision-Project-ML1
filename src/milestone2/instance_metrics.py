
import io

from copy import deepcopy
from contextlib import redirect_stdout

import numpy as np
import torch

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools import mask as mask_utils


# ============================================================
# 1. Settings
# ============================================================

PET_CLASS_ID = 1

MASK_THRESHOLD = 0.5

METRIC_NAMES = [

    "box_ap50",

    "box_ap50_95",

    "mask_ap50",

    "mask_ap50_95"
]


# ============================================================
# 2. Encode binary masks using COCO RLE
# ============================================================

def encode_binary_mask(mask):

    if isinstance(mask, torch.Tensor):

        mask = mask.detach().cpu().numpy()

    mask = np.asarray(mask)

    if mask.ndim != 2:

        raise ValueError(
            "Mask must have two dimensions."
        )

    if not np.isin(mask, [0, 1]).all():

        raise ValueError(
            "Mask must be binary."
        )

    mask = np.asfortranarray(
        mask,
        dtype=np.uint8
    )

    rle = mask_utils.encode(mask)

    # Convert bytes into a JSON-compatible string.

    if isinstance(rle["counts"], bytes):

        rle["counts"] = (
            rle["counts"].decode("ascii")
        )

    return rle


# ============================================================
# 3. Convert torchvision boxes into COCO format
#
# Torchvision: xmin, ymin, xmax, ymax
# COCO:        xmin, ymin, width, height
# ============================================================

def xyxy_to_xywh(box):

    xmin, ymin, xmax, ymax = [
        float(value)
        for value in box
    ]

    width = xmax - xmin

    height = ymax - ymin

    if width <= 0 or height <= 0:

        raise ValueError(
            f"Invalid bounding box: {box}"
        )

    return [
        xmin,
        ymin,
        width,
        height
    ]


# ============================================================
# 4. COCO instance segmentation metrics
# ============================================================

class InstanceMetrics:

    def __init__(
        self,
        mask_threshold=MASK_THRESHOLD
    ):

        if not 0 < mask_threshold < 1:

            raise ValueError(
                "Invalid mask threshold."
            )

        self.mask_threshold = mask_threshold

        self.reset()


    # ========================================================
    # 5. Reset evaluation state
    # ========================================================

    def reset(self):

        self.images = []

        self.annotations = []

        self.box_predictions = []

        self.mask_predictions = []

        self.image_ids = set()

        self.annotation_id = 1


    # ========================================================
    # 6. Add predictions and targets for one batch
    # ========================================================

    @torch.no_grad()
    def update(self, predictions, targets):

        if len(predictions) != len(targets):

            raise ValueError(
                "Different numbers of predictions and targets."
            )

        for prediction, target in zip(
            predictions,
            targets
        ):

            self.add_image(
                prediction,
                target
            )


    # ========================================================
    # 7. Add one image and its annotations
    # ========================================================

    def add_image(self, prediction, target):

        image_id = int(
            target["image_id"].item()
        ) + 1

        if image_id in self.image_ids:

            raise ValueError(
                f"Duplicate image ID: {image_id}"
            )

        height, width = (
            target["masks"].shape[-2:]
        )

        self.image_ids.add(image_id)

        self.images.append({

            "id": image_id,

            "height": int(height),

            "width": int(width)
        })

        # ----------------------------------------------------
        # Ground truth annotations
        # ----------------------------------------------------

        gt_boxes = (
            target["boxes"].detach().cpu()
        )

        gt_labels = (
            target["labels"].detach().cpu()
        )

        gt_masks = target["masks"]

        gt_areas = (
            target["area"].detach().cpu()
        )

        gt_iscrowd = (
            target["iscrowd"].detach().cpu()
        )

        number_gt = len(gt_labels)

        assert gt_boxes.shape == (
            number_gt, 4
        )

        assert gt_masks.shape == (
            number_gt, height, width
        )

        for index in range(number_gt):

            label = int(gt_labels[index].item())

            if label != PET_CLASS_ID:

                raise ValueError(
                    "Unexpected ground truth category."
                )

            segmentation = encode_binary_mask(
                gt_masks[index]
            )

            mask_area = float(
                mask_utils.area(segmentation)
            )

            assert mask_area > 0

            assert mask_area == float(
                gt_areas[index].item()
            )

            annotation = {

                "id": self.annotation_id,

                "image_id": image_id,

                "category_id": PET_CLASS_ID,

                "bbox": xyxy_to_xywh(
                    gt_boxes[index].tolist()
                ),

                "segmentation": segmentation,

                "area": mask_area,

                "iscrowd": int(
                    gt_iscrowd[index].item()
                )
            }

            self.annotations.append(annotation)

            self.annotation_id += 1

        # ----------------------------------------------------
        # Model predictions
        # ----------------------------------------------------

        boxes = (
            prediction["boxes"]
            .detach()
            .cpu()
            .float()
        )

        labels = (
            prediction["labels"]
            .detach()
            .cpu()
        )

        scores = (
            prediction["scores"]
            .detach()
            .cpu()
            .float()
        )

        masks = prediction["masks"]

        number_predictions = len(labels)

        assert boxes.shape == (
            number_predictions, 4
        )

        assert scores.shape == (
            number_predictions,
        )

        assert masks.shape == (

            number_predictions,

            1,

            height,

            width
        )

        assert torch.isfinite(boxes).all()

        assert torch.isfinite(scores).all()

        assert ((scores >= 0) & (scores <= 1)).all()

        # Keep predictions ranked by confidence.

        order = torch.argsort(
            scores,
            descending=True,
            stable=True
        )[:100]

        for index in order.tolist():

            label = int(
                labels[index].item()
            )

            if label != PET_CLASS_ID:

                raise ValueError(
                    "Unexpected predicted category."
                )

            score = float(
                scores[index].item()
            )

            bbox = xyxy_to_xywh(
                boxes[index].tolist()
            )

            # -----------------------------------------------
            # Box AP result
            # -----------------------------------------------

            self.box_predictions.append({

                "image_id": image_id,

                "category_id": PET_CLASS_ID,

                "bbox": bbox,

                "score": score
            })

            # -----------------------------------------------
            # Mask AP result
            #
            # Threshold one mask at a time to avoid copying
            # every floating-point mask to CPU memory.
            # -----------------------------------------------

            probability_mask = masks[index, 0]

            if not torch.isfinite(
                probability_mask
            ).all().item():

                raise ValueError(
                    "Non-finite mask prediction."
                )

            binary_mask = (

                probability_mask >= self.mask_threshold

            ).to(torch.uint8)

            rle = encode_binary_mask(
                binary_mask
            )

            # Keep segmentation results separate from box
            # results so COCO uses the correct mask area.

            self.mask_predictions.append({

                "image_id": image_id,

                "category_id": PET_CLASS_ID,

                "segmentation": rle,

                "score": score
            })


    # ========================================================
    # 8. Build COCO ground truth dataset
    # ========================================================

    def create_ground_truth(self):

        coco_gt = COCO()

        coco_gt.dataset = {

            "info": {

                "description":
                    "Oxford-IIIT Pet Instance Segmentation"
            },

            "licenses": [],

            "images": deepcopy(self.images),

            "annotations": deepcopy(self.annotations),

            "categories": [

                {

                    "id": PET_CLASS_ID,

                    "name": "pet",

                    "supercategory": "animal"
                }
            ]
        }

        coco_gt.createIndex()

        return coco_gt


    # ========================================================
    # 9. Handle empty predictions safely
    # ========================================================

    def create_detections(self, coco_gt, results):

        if len(results) > 0:

            return coco_gt.loadRes(
                deepcopy(results)
            )

        # Standard loadRes may fail for an empty list.

        coco_dt = COCO()

        coco_dt.dataset = {

            "info": deepcopy(
                coco_gt.dataset["info"]
            ),

            "images": deepcopy(
                coco_gt.dataset["images"]
            ),

            "categories": deepcopy(
                coco_gt.dataset["categories"]
            ),

            "annotations": []
        }

        coco_dt.createIndex()

        return coco_dt


    # ========================================================
    # 10. Run standard COCO evaluation
    # ========================================================

    def evaluate_coco(
        self,
        predictions,
        iou_type,
        verbose=False
    ):

        output = io.StringIO()

        with redirect_stdout(output):

            coco_gt = self.create_ground_truth()

            coco_dt = self.create_detections(
                coco_gt,
                predictions
            )

            evaluator = COCOeval(

                coco_gt,

                coco_dt,

                iouType=iou_type
            )

            evaluator.params.imgIds = sorted(
                self.image_ids
            )

            evaluator.params.catIds = [
                PET_CLASS_ID
            ]

            evaluator.params.maxDets = [
                1, 10, 100
            ]

            evaluator.params.iouThrs = (
                np.linspace(
                    0.50,
                    0.95,
                    10
                )
            )

            evaluator.params.recThrs = (
                np.linspace(
                    0.0,
                    1.0,
                    101
                )
            )

            evaluator.evaluate()

            evaluator.accumulate()

            evaluator.summarize()

        if verbose:

            print(output.getvalue())

        ap50_95 = float(
            evaluator.stats[0]
        )

        ap50 = float(
            evaluator.stats[1]
        )

        return {

            "ap50": (
                ap50
                if ap50 >= 0
                else float("nan")
            ),

            "ap50_95": (
                ap50_95
                if ap50_95 >= 0
                else float("nan")
            )
        }


    # ========================================================
    # 11. Compute all required metrics
    # ========================================================

    def compute(self, verbose=False):

        if not self.images:

            raise RuntimeError(
                "No images have been evaluated."
            )

        box_results = self.evaluate_coco(

            self.box_predictions,

            iou_type="bbox",

            verbose=verbose
        )

        mask_results = self.evaluate_coco(

            self.mask_predictions,

            iou_type="segm",

            verbose=verbose
        )

        return {

            "box_ap50":
                box_results["ap50"],

            "box_ap50_95":
                box_results["ap50_95"],

            "mask_ap50":
                mask_results["ap50"],

            "mask_ap50_95":
                mask_results["ap50_95"],

            "number_of_images":
                len(self.images),

            "number_of_gt_objects":
                len(self.annotations),

            "number_of_predictions":
                len(self.box_predictions),

            "empty_gt_images":
                len(self.images)
                - len(self.annotations)
        }
