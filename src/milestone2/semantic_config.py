
from dataclasses import dataclass


@dataclass
class SemanticConfig:

    model_name: str = "unet_resnet34"

    num_classes: int = 3

    image_size: int = 256

    pretrained: bool = True

    freeze_encoder: bool = False

    learning_rate: float = 1e-4

    weight_decay: float = 1e-4

    batch_size: int = 16

    max_epochs: int = 20

    patience: int = 5

    num_workers: int = 0

    mixed_precision: bool = True

    seed: int = 42
