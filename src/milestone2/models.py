
import torch
import torch.nn as nn

from torchvision.models import (
    efficientnet_b0,
    EfficientNet_B0_Weights
)

from .datasets import NUM_CLASSES


# ============================================================
# 1. Build EfficientNet-B0
# ============================================================

def build_efficientnet_b0(
    num_classes=NUM_CLASSES,
    unfreeze_stages=1,
    dropout=0.2,
    pretrained=True
):

    # Load ImageNet pretrained weights
    weights = (
        EfficientNet_B0_Weights.IMAGENET1K_V1
        if pretrained else None
    )

    model = efficientnet_b0(weights=weights)

    # --------------------------------------------------------
    # Replace classification head
    # --------------------------------------------------------

    in_features = model.classifier[1].in_features

    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes)
    )

    # --------------------------------------------------------
    # Validate freezing configuration
    # --------------------------------------------------------

    if unfreeze_stages not in (0, 1, 2, "all"):
        raise ValueError("Invalid unfreeze_stages value")

    if not pretrained and unfreeze_stages != "all":
        raise ValueError(
            "Randomly initialized backbone should not be frozen"
        )

    # --------------------------------------------------------
    # Freeze the backbone
    # --------------------------------------------------------

    for param in model.features.parameters():
        param.requires_grad = False

    # --------------------------------------------------------
    # Unfreeze selected stages
    # --------------------------------------------------------

    if unfreeze_stages == "all":

        for param in model.features.parameters():
            param.requires_grad = True

    elif unfreeze_stages > 0:

        # Last MBConv stages + final convolution
        for block in model.features[-(unfreeze_stages + 1):]:

            for param in block.parameters():
                param.requires_grad = True

    # --------------------------------------------------------
    # Always train the new classification head
    # --------------------------------------------------------

    for param in model.classifier.parameters():
        param.requires_grad = True

    return model


# ============================================================
# 2. Keep frozen feature blocks in evaluation mode
# ============================================================

def set_frozen_blocks_eval(model):

    for block in model.features:

        if not any(p.requires_grad for p in block.parameters()):
            block.eval()


# ============================================================
# 3. Calculate model parameters
# ============================================================

def count_parameters(model):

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
        "trainable_percentage": 100 * trainable / total
    }


# ============================================================
# 4. Build Swin-Tiny
# ============================================================

from torchvision.models import (
    swin_t,
    Swin_T_Weights
)


def build_swin_tiny(
    num_classes=NUM_CLASSES,
    unfreeze_stages=1,
    dropout=0.2,
    pretrained=True
):

    # Load ImageNet pretrained weights
    weights = (
        Swin_T_Weights.IMAGENET1K_V1
        if pretrained else None
    )

    model = swin_t(weights=weights)

    # --------------------------------------------------------
    # Replace the classification head
    # --------------------------------------------------------

    in_features = model.head.in_features

    model.head = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes)
    )

    # --------------------------------------------------------
    # Validate freezing configuration
    # --------------------------------------------------------

    if unfreeze_stages not in (0, 1, 2, "all"):
        raise ValueError("Invalid unfreeze_stages value")

    if not pretrained and unfreeze_stages != "all":
        raise ValueError(
            "Randomly initialized backbone should not be frozen"
        )

    # --------------------------------------------------------
    # Freeze all pretrained parameters
    # --------------------------------------------------------

    for param in model.parameters():
        param.requires_grad = False

    # --------------------------------------------------------
    # Unfreeze selected stages
    # --------------------------------------------------------

    if unfreeze_stages == "all":

        for param in model.parameters():
            param.requires_grad = True

    elif unfreeze_stages > 0:

        start_index = 8 - (2 * unfreeze_stages - 1)

        for block in model.features[start_index:]:

            for param in block.parameters():
                param.requires_grad = True

        # Final Layer Normalization
        for param in model.norm.parameters():
            param.requires_grad = True

    # Always train the new classification head
    for param in model.head.parameters():
        param.requires_grad = True

    return model

# ============================================================
# 5. Build ConvNeXt-Tiny
# ============================================================

from torchvision.models import (
    convnext_tiny,
    ConvNeXt_Tiny_Weights
)


def build_convnext_tiny(
    num_classes=NUM_CLASSES,
    unfreeze_stages=1,
    dropout=0.2,
    pretrained=True
):

    # Load ImageNet pretrained weights
    weights = (
        ConvNeXt_Tiny_Weights.IMAGENET1K_V1
        if pretrained else None
    )

    model = convnext_tiny(weights=weights)

    # --------------------------------------------------------
    # Replace classification head
    # --------------------------------------------------------

    in_features = model.classifier[2].in_features

    # Preserve the original pretrained normalization
    original_norm = model.classifier[0]

    model.classifier = nn.Sequential(
        original_norm,
        nn.Flatten(1),
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes)
    )

    # --------------------------------------------------------
    # Validate freezing configuration
    # --------------------------------------------------------

    if unfreeze_stages not in (0, 1, 2, "all"):
        raise ValueError("Invalid unfreeze_stages value")

    if not pretrained and unfreeze_stages != "all":
        raise ValueError(
            "Randomly initialized backbone should not be frozen"
        )

    # --------------------------------------------------------
    # Freeze all parameters
    # --------------------------------------------------------

    for param in model.parameters():
        param.requires_grad = False

    # --------------------------------------------------------
    # Unfreeze selected stages
    # --------------------------------------------------------

    if unfreeze_stages == "all":

        for param in model.parameters():
            param.requires_grad = True

    elif unfreeze_stages > 0:

        start_index = 8 - (2 * unfreeze_stages - 1)

        for block in model.features[start_index:]:

            for param in block.parameters():
                param.requires_grad = True

        # Train the final pretrained normalization
        for param in model.classifier[0].parameters():
            param.requires_grad = True

    # --------------------------------------------------------
    # Always train the new linear layer
    # --------------------------------------------------------

    for param in model.classifier[-1].parameters():
        param.requires_grad = True

    return model
