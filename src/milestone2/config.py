
from dataclasses import dataclass


@dataclass
class ClassificationConfig:

    # Model settings
    model_name: str = "efficientnet_b0"
    num_classes: int = 37
    dropout: float = 0.2
    unfreeze_stages: int | str = 1
    pretrained: bool = True

    # Training hyperparameters
    learning_rate: float = 1e-4
    batch_size: int = 16
    weight_decay: float = 1e-4
    label_smoothing: float = 0.0

    # Training budget
    max_epochs: int = 20
    patience: int = 5

    # Hardware settings
    num_workers: int = 0
    mixed_precision: bool = True

    # Reproducibility
    seed: int = 42
