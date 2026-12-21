
import torch
import torch.nn as nn

import segmentation_models_pytorch as smp

from src.milestone2.semantic_dataset import (
    NUM_SEGMENTATION_CLASSES
)


# ============================================================
# 1. Model configuration
# ============================================================

MODEL_NAME = "unet_resnet34"

ENCODER_NAME = "resnet34"

ENCODER_DEPTH = 5

DECODER_CHANNELS = (
    256,
    128,
    64,
    32,
    16
)


# ============================================================
# 2. Build U-Net with ResNet34 encoder
# ============================================================

def build_semantic_model(
    num_classes=NUM_SEGMENTATION_CLASSES,
    pretrained=True,
    freeze_encoder=False
):

    if freeze_encoder and not pretrained:

        raise ValueError(
            "Cannot freeze a randomly initialized encoder."
        )

    encoder_weights = (
        "imagenet"
        if pretrained
        else None
    )

    model = smp.Unet(

        encoder_name=ENCODER_NAME,

        encoder_depth=ENCODER_DEPTH,

        encoder_weights=encoder_weights,

        decoder_channels=DECODER_CHANNELS,

        in_channels=3,

        classes=num_classes,

        activation=None
    )

    # --------------------------------------------------------
    # Configure encoder training
    # --------------------------------------------------------

    for parameter in model.encoder.parameters():

        parameter.requires_grad = (
            not freeze_encoder
        )

    # --------------------------------------------------------
    # Decoder must always be trainable
    # --------------------------------------------------------

    for parameter in model.decoder.parameters():

        parameter.requires_grad = True

    # --------------------------------------------------------
    # Segmentation head must always be trainable
    # --------------------------------------------------------

    for parameter in model.segmentation_head.parameters():

        parameter.requires_grad = True

    return model


# ============================================================
# 3. Keep frozen encoder in evaluation mode
# ============================================================

def set_frozen_encoder_eval(model):

    encoder_trainable = any(

        parameter.requires_grad

        for parameter in model.encoder.parameters()
    )

    if not encoder_trainable:

        model.encoder.eval()


# ============================================================
# 4. Count model parameters
# ============================================================

def count_semantic_parameters(model):

    total = sum(

        p.numel()

        for p in model.parameters()
    )

    trainable = sum(

        p.numel()

        for p in model.parameters()

        if p.requires_grad
    )

    frozen = total - trainable

    return {

        "total": total,

        "trainable": trainable,

        "frozen": frozen,

        "trainable_percentage":
            100 * trainable / total
    }


# ============================================================
# 5. Count parameters of each model component
# ============================================================

def count_component_parameters(model):

    components = {

        "encoder": model.encoder,

        "decoder": model.decoder,

        "segmentation_head":
            model.segmentation_head
    }

    results = {}

    for name, component in components.items():

        results[name] = count_semantic_parameters(
            component
        )

    return results
