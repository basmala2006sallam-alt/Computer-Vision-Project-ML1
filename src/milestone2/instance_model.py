
import torch

from torchvision.models.detection import (
    MaskRCNN,
    maskrcnn_resnet50_fpn,
    MaskRCNN_ResNet50_FPN_Weights
)

from torchvision.models.detection.backbone_utils import (
    resnet_fpn_backbone
)

from torchvision.models.detection.faster_rcnn import (
    FastRCNNPredictor
)

from torchvision.models.detection.mask_rcnn import (
    MaskRCNNPredictor
)

from torchvision.ops.misc import FrozenBatchNorm2d

from src.milestone2.instance_dataset import (
    NUM_INSTANCE_CLASSES
)


# ============================================================
# 1. Model settings
# ============================================================

MODEL_NAME = "maskrcnn_resnet50_fpn"

DEFAULT_MIN_SIZE = 256

DEFAULT_MAX_SIZE = 384

TRAINABLE_BACKBONE_LAYERS = 3

MASK_HIDDEN_CHANNELS = 256

BOX_SCORE_THRESHOLD = 0.001

MASK_THRESHOLD = 0.5

DETECTIONS_PER_IMAGE = 100


RESOLUTION_CONFIGS = {

    "small": (256, 384),

    "medium": (384, 512),

    "large": (512, 768),

    "default": (800, 1333)
}


# ============================================================
# 2. Validate model configuration
# ============================================================

def validate_model_config(
    num_classes,
    min_size,
    max_size,
    trainable_backbone_layers
):

    if num_classes != 2:

        raise ValueError(
            "Expected background and pet classes."
        )

    if min_size <= 0:

        raise ValueError(
            "min_size must be positive."
        )

    if max_size < min_size:

        raise ValueError(
            "max_size must be greater than or equal to min_size."
        )

    if not 0 <= trainable_backbone_layers <= 5:

        raise ValueError(
            "Trainable backbone layers must be between 0 and 5."
        )


# ============================================================
# 3. Build configurable Mask R-CNN
# ============================================================

def build_instance_model(
    num_classes=NUM_INSTANCE_CLASSES,
    pretrained=True,
    trainable_backbone_layers=TRAINABLE_BACKBONE_LAYERS,
    min_size=DEFAULT_MIN_SIZE,
    max_size=DEFAULT_MAX_SIZE
):

    validate_model_config(
        num_classes,
        min_size,
        max_size,
        trainable_backbone_layers
    )

    model_settings = {

        "min_size": min_size,

        "max_size": max_size,

        "box_score_thresh": BOX_SCORE_THRESHOLD,

        "box_detections_per_img": DETECTIONS_PER_IMAGE
    }

    # --------------------------------------------------------
    # A. COCO pretrained model
    # --------------------------------------------------------

    if pretrained:

        model = maskrcnn_resnet50_fpn(

            weights=(
                MaskRCNN_ResNet50_FPN_Weights.COCO_V1
            ),

            weights_backbone=None,

            trainable_backbone_layers=(
                trainable_backbone_layers
            ),

            **model_settings
        )

        # Replace COCO classification and box predictor.

        box_in_features = (

            model.roi_heads
            .box_predictor
            .cls_score
            .in_features
        )

        model.roi_heads.box_predictor = (

            FastRCNNPredictor(

                box_in_features,

                num_classes
            )
        )

        # Replace COCO mask predictor.

        mask_in_channels = (

            model.roi_heads
            .mask_predictor
            .conv5_mask
            .in_channels
        )

        model.roi_heads.mask_predictor = (

            MaskRCNNPredictor(

                mask_in_channels,

                MASK_HIDDEN_CHANNELS,

                num_classes
            )
        )

    # --------------------------------------------------------
    # B. Rebuild identical architecture without downloading
    # pretrained weights.
    #
    # Used for checkpoint restoration and architecture tests.
    # --------------------------------------------------------

    else:

        backbone = resnet_fpn_backbone(

            backbone_name="resnet50",

            weights=None,

            norm_layer=FrozenBatchNorm2d,

            trainable_layers=trainable_backbone_layers
        )

        model = MaskRCNN(

            backbone=backbone,

            num_classes=num_classes,

            **model_settings
        )

    # Preserve the normalization behavior of COCO_V1.

    for module in model.modules():

        if isinstance(module, FrozenBatchNorm2d):

            module.eps = 0.0

    return model


# ============================================================
# 4. Parameter counts
# ============================================================

def count_instance_parameters(model):

    total = sum(

        p.numel()

        for p in model.parameters()
    )

    trainable = sum(

        p.numel()

        for p in model.parameters()

        if p.requires_grad
    )

    return {

        "total": total,

        "trainable": trainable,

        "frozen": total - trainable,

        "trainable_percentage":
            100 * trainable / total
    }


# ============================================================
# 5. Parameter counts by component
# ============================================================

def count_instance_components(model):

    components = {

        "resnet50_backbone":
            model.backbone.body,

        "fpn":
            model.backbone.fpn,

        "rpn":
            model.rpn,

        "box_head":
            model.roi_heads.box_head,

        "box_predictor":
            model.roi_heads.box_predictor,

        "mask_head":
            model.roi_heads.mask_head,

        "mask_predictor":
            model.roi_heads.mask_predictor
    }

    return {

        name: count_instance_parameters(component)

        for name, component in components.items()
    }


# ============================================================
# 6. Backbone stage configuration
# ============================================================

def get_backbone_stage_status(model):

    stages = [

        "conv1",

        "layer1",

        "layer2",

        "layer3",

        "layer4"
    ]

    results = {}

    for name in stages:

        module = getattr(
            model.backbone.body,
            name
        )

        counts = count_instance_parameters(
            module
        )

        results[name] = {

            **counts,

            "status": (

                "TRAINABLE"

                if counts["trainable"] > 0

                else "FROZEN"
            )
        }

    return results


# ============================================================
# 7. Move detection targets to GPU
# ============================================================

def move_targets_to_device(targets, device):

    return [

        {

            key: value.to(

                device,

                non_blocking=True
            )

            for key, value in target.items()
        }

        for target in targets
    ]
