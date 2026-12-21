
import argparse

from src.milestone2.config import ClassificationConfig

from src.milestone2.models import (
    build_efficientnet_b0,
    build_swin_tiny,
    build_convnext_tiny
)

from src.milestone2.train import (
    fit,
    set_seed
)


# ============================================================
# 1. Available classification models
# ============================================================

MODEL_BUILDERS = {
    "efficientnet_b0": build_efficientnet_b0,
    "swin_tiny": build_swin_tiny,
    "convnext_tiny": build_convnext_tiny
}


# ============================================================
# 2. Initial experiment configurations
# ============================================================

TRIAL_CONFIGS = {

    1: {
        "learning_rate": 1e-4,
        "unfreeze_stages": 1
    },

    2: {
        "learning_rate": 3e-5,
        "unfreeze_stages": 1
    },

    3: {
        "learning_rate": 1e-4,
        "unfreeze_stages": 2
    },

    4: {
        "learning_rate": 3e-5,
        "unfreeze_stages": 2
    },

    5: {
        "learning_rate": 3e-4,
        "unfreeze_stages": 1
    },

    6: {
        "learning_rate": 3e-4,
        "unfreeze_stages": 2
    },

    7: {
        "learning_rate": 1e-5,
        "unfreeze_stages": 1
    },

    8: {
        "learning_rate": 1e-5,
        "unfreeze_stages": 2
    }
}


# ============================================================
# 3. Run one official experiment
# ============================================================

def run_experiment(model_name, trial_number):

    if model_name not in MODEL_BUILDERS:

        raise ValueError(
            f"Unknown model: {model_name}"
        )

    if trial_number not in TRIAL_CONFIGS:

        raise ValueError(
            f"Invalid trial number: {trial_number}"
        )

    trial_settings = TRIAL_CONFIGS[trial_number]

    # --------------------------------------------------------
    # Create experiment configuration
    # --------------------------------------------------------

    config = ClassificationConfig(
        model_name=model_name,
        batch_size=16,
        **trial_settings
    )

    run_name = (
        f"{model_name}_trial_{trial_number:02d}"
    )

    print("\n========================================")
    print("OFFICIAL CLASSIFICATION EXPERIMENT")
    print("========================================")

    print("Run name:", run_name)
    print("Model:", config.model_name)
    print("Trial:", trial_number)
    print("Learning rate:", config.learning_rate)
    print("Batch size:", config.batch_size)
    print("Unfrozen stages:", config.unfreeze_stages)
    print("Dropout:", config.dropout)
    print("Weight decay:", config.weight_decay)
    print("Label smoothing:", config.label_smoothing)
    print("Max epochs:", config.max_epochs)
    print("Patience:", config.patience)
    print("Mixed precision:", config.mixed_precision)
    print("Seed:", config.seed)

    # --------------------------------------------------------
    # Set seed before model initialization
    # --------------------------------------------------------

    set_seed(config.seed)

    # --------------------------------------------------------
    # Build a fresh ImageNet-pretrained model
    # --------------------------------------------------------

    model = MODEL_BUILDERS[model_name](
        num_classes=config.num_classes,
        unfreeze_stages=config.unfreeze_stages,
        dropout=config.dropout,
        pretrained=config.pretrained
    )

    # --------------------------------------------------------
    # Train and validate
    # --------------------------------------------------------

    summary = fit(
        model=model,
        config=config,
        run_name=run_name
    )

    return summary


# ============================================================
# 4. Command-line interface
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Milestone 2 Initial Classification Trials"
    )

    parser.add_argument(
        "--model",
        choices=list(MODEL_BUILDERS.keys()),
        required=True
    )

    parser.add_argument(
        "--trial",
        type=int,
        choices=list(TRIAL_CONFIGS.keys()),
        required=True
    )

    args = parser.parse_args()

    run_experiment(
        model_name=args.model,
        trial_number=args.trial
    )


if __name__ == "__main__":

    main()
