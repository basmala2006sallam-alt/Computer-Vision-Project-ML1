import numpy as np
import torch

from torch import nn
from PIL import Image
from torchvision import transforms

from torchvision.models import (
    vit_b_16,
    ViT_B_16_Weights
)


# ==================================================
# 1. MODEL CONFIGURATION
# ==================================================

MODEL_NAME = "ViT-B/16"

WEIGHTS = ViT_B_16_Weights.IMAGENET1K_V1

IMAGE_SIZE = 224

FEATURE_COUNT = 768

IMAGENET_MEAN = [0.485, 0.456, 0.406]

IMAGENET_STD = [0.229, 0.224, 0.225]


# ==================================================
# 2. SELECT COMPUTATION DEVICE
# ==================================================

def get_device():

    if torch.cuda.is_available():

        return torch.device("cuda")

    return torch.device("cpu")


# ==================================================
# 3. LOAD FROZEN PRETRAINED MODEL
# ==================================================

def load_backbone(device):

    model = vit_b_16(
        weights=WEIGHTS
    )

    assert model.hidden_dim == FEATURE_COUNT

    # Remove the classification head
    model.heads = nn.Identity()

    # Freeze all model parameters
    model.requires_grad_(False)

    # Evaluation mode
    model.eval()

    model = model.to(device)

    return model


# ==================================================
# 4. IMAGE PREPROCESSING
# ==================================================

def create_backbone_transform():

    return transforms.Compose([

        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=transforms.InterpolationMode.BILINEAR,
            antialias=True
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        )
    ])


def preprocess_backbone_image(image, transform):

    if (
        image.ndim != 3
        or image.shape[2] != 3
        or image.dtype != np.uint8
        or image.size == 0
    ):

        raise ValueError(
            "Expected non-empty uint8 RGB image"
        )

    pil_image = Image.fromarray(image)

    tensor = transform(pil_image)

    assert tensor.shape == (
        3, IMAGE_SIZE, IMAGE_SIZE
    )

    return tensor


# ==================================================
# 5. EXTRACT BATCH OF FEATURE VECTORS
# ==================================================

@torch.inference_mode()
def extract_backbone_batch(
    model,
    image_batch,
    device
):

    image_batch = image_batch.to(device)

    embeddings = model(image_batch)

    expected_shape = (
        len(image_batch),
        FEATURE_COUNT
    )

    if embeddings.shape != expected_shape:

        raise ValueError(
            f"Unexpected embedding shape: "
            f"{embeddings.shape}"
        )

    features = (
        embeddings
        .cpu()
        .numpy()
        .astype(np.float32)
    )

    if not np.all(np.isfinite(features)):

        raise ValueError(
            "Invalid backbone features"
        )

    return features


# ==================================================
# 6. FEATURE NAMES
# ==================================================

def get_backbone_feature_names():

    return [

        f"vit_b16_cls_{i:03d}"

        for i in range(FEATURE_COUNT)
    ]
