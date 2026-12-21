
import tempfile

from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import src.milestone2.semantic_train as training

from src.milestone2.semantic_config import (
    SemanticConfig
)

from tests.milestone2.test_semantic_training import (
    create_test_loaders
)


def main():

    print("\n========================================")
    print("SEMANTIC EARLY STOPPING TEST")
    print("========================================")

    train_loader, val_loader = create_test_loaders()

    config = SemanticConfig(

        batch_size=2,

        max_epochs=4,

        patience=1,

        learning_rate=1e-4,

        seed=42
    )

    original_epoch = training.run_semantic_epoch

    first_val_result = None

    def controlled_epoch(*args, **kwargs):

        nonlocal first_val_result

        result = original_epoch(
            *args,
            **kwargs
        )

        # Keep TRAIN results unchanged.

        if kwargs.get("optimizer") is not None:

            return result

        # Simulate a validation plateau.

        if first_val_result is None:

            first_val_result = deepcopy(result)

        return deepcopy(first_val_result)

    with tempfile.TemporaryDirectory() as temp:

        root = Path(temp)

        with patch.object(

            training,

            "run_semantic_epoch",

            side_effect=controlled_epoch
        ):

            summary = training.fit_semantic(

                config=config,

                run_name="early_stopping_test",

                train_loader=train_loader,

                val_loader=val_loader,

                output_root=root
            )

        assert summary["epochs_completed"] == 2

        assert summary["best_epoch"] == 1

        history_path = (

            root
            / "results"
            / "milestone2"
            / "semantic_segmentation"
            / "early_stopping_test"
            / "history.csv"
        )

        history = pd.read_csv(history_path)

        assert len(history) == 2

        assert np.isclose(

            history.iloc[0]["val_mean_iou"],

            history.iloc[1]["val_mean_iou"]
        )

        checkpoint = torch.load(

            summary["checkpoint_path"],

            map_location="cpu",

            weights_only=True
        )

        assert checkpoint["epoch"] == 1

        print("\nValidation plateau: PASS")

        print("Early stopping after epoch 2: PASS")

        print("Best epoch remains epoch 1: PASS")

        print("Best checkpoint preserved: PASS")

    print("Temporary files cleaned: PASS")

    print("\nALL EARLY STOPPING TESTS PASSED")


if __name__ == "__main__":

    main()
