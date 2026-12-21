
from dataclasses import dataclass


@dataclass
class InstanceConfig:

    model_name: str = "maskrcnn_resnet50_fpn"

    num_classes: int = 2

    pretrained: bool = True

    min_size: int = 256

    max_size: int = 384

    trainable_backbone_layers: int = 3

    learning_rate: float = 1e-4

    weight_decay: float = 1e-4

    batch_size: int = 2

    gradient_accumulation_steps: int = 1

    max_epochs: int = 20

    patience: int = 5

    num_workers: int = 0

    mixed_precision: bool = True

    seed: int = 42
