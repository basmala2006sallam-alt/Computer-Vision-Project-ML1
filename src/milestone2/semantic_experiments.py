
import argparse
import math

from dataclasses import asdict

import pandas as pd

from src.milestone2.datasets import (
    PROJECT_ROOT
)

from src.milestone2.semantic_config import (
    SemanticConfig
)

from src.milestone2.semantic_train import (
    fit_semantic
)


# ============================================================
# 1. Official experiment configurations
# ============================================================

TRIAL_CONFIGS = {

    1: {"learning_rate": 1e-4},

    2: {"learning_rate": 3e-4},

    3: {"learning_rate": 3e-5},

    4: {"learning_rate": 1e-3}
}


RESULTS_ROOT = (

    PROJECT_ROOT
    / "results"
    / "milestone2"
    / "semantic_segmentation"
)

CHECKPOINTS_ROOT = (

    PROJECT_ROOT
    / "checkpoints"
    / "milestone2"
    / "semantic_segmentation"
)

COMPARISON_DIR = (

    RESULTS_ROOT
    / "trial_comparison"
)


# ============================================================
# 2. Create configuration
# ============================================================

def create_config(trial):

    if trial not in TRIAL_CONFIGS:

        raise ValueError(
            f"Unknown trial: {trial}"
        )

    trial_settings = TRIAL_CONFIGS[trial]

    return SemanticConfig(

        model_name="unet_resnet34",

        num_classes=3,

        image_size=256,

        pretrained=True,

        freeze_encoder=False,

        learning_rate=trial_settings["learning_rate"],

        weight_decay=1e-4,

        batch_size=16,

        max_epochs=20,

        patience=5,

        num_workers=0,

        mixed_precision=True,

        seed=42
    )


# ============================================================
# 3. Run name
# ============================================================

def get_run_name(trial):

    return f"unet_resnet34_trial_{trial:02d}"


# ============================================================
# 4. Check whether a trial has already completed
# ============================================================

def load_completed_trial(trial):

    run_name = get_run_name(trial)

    results_dir = RESULTS_ROOT / run_name

    checkpoint_dir = CHECKPOINTS_ROOT / run_name

    if not results_dir.exists() and not checkpoint_dir.exists():

        return None

    required_files = [

        results_dir / "config.csv",

        results_dir / "history.csv",

        results_dir / "summary.csv",

        checkpoint_dir / "best_model.pth"
    ]

    if not all(path.is_file() for path in required_files):

        raise RuntimeError(

            f"Incomplete experiment: {run_name}. "

            "Inspect the existing results before rerunning."
        )

    saved_config = pd.read_csv(

        results_dir / "config.csv"

    ).iloc[0]

    expected_config = asdict(
        create_config(trial)
    )

    # Verify existing experiment configuration.

    for key, expected in expected_config.items():

        actual = saved_config[key]

        if isinstance(expected, float):

            matches = math.isclose(

                float(actual),

                expected,

                rel_tol=1e-9,

                abs_tol=1e-12
            )

        else:

            matches = actual == expected

        if not matches:

            raise RuntimeError(

                f"Configuration mismatch in {run_name}: "

                f"{key} = {actual}, expected {expected}"
            )

    summary = pd.read_csv(

        results_dir / "summary.csv"

    ).iloc[0].to_dict()

    history = pd.read_csv(

        results_dir / "history.csv"
    )

    assert len(history) == int(
        summary["epochs_completed"]
    )

    best_row = history.loc[
        history["val_mean_iou"].idxmax()
    ]

    assert int(best_row["epoch"]) == int(
        summary["best_epoch"]
    )

    assert math.isclose(

        float(best_row["val_mean_iou"]),

        float(summary["best_val_mean_iou"]),

        abs_tol=1e-10
    )

    return summary


# ============================================================
# 5. Run one official experiment
# ============================================================

def run_experiment(trial):

    run_name = get_run_name(trial)

    config = create_config(trial)

    previous_summary = load_completed_trial(trial)

    if previous_summary is not None:

        print(f"\n{run_name}: ALREADY COMPLETED")

        return previous_summary

    print("\n========================================")

    print("OFFICIAL SEMANTIC EXPERIMENT")

    print("========================================")

    print("Trial:", trial)

    print("Run:", run_name)

    print("Learning rate:", config.learning_rate)

    print("Batch size:", config.batch_size)

    print("Max epochs:", config.max_epochs)

    print("Patience:", config.patience)

    print("Mixed precision:", config.mixed_precision)

    print("Seed:", config.seed)

    summary = fit_semantic(

        config=config,

        run_name=run_name
    )

    return summary


# ============================================================
# 6. Collect all completed experiments
# ============================================================

def compare_experiments():

    rows = []

    for trial in sorted(TRIAL_CONFIGS):

        summary = load_completed_trial(trial)

        if summary is None:

            continue

        config = create_config(trial)

        row = {

            "trial": trial,

            "learning_rate":
                config.learning_rate,

            "batch_size":
                config.batch_size,

            "max_epochs":
                config.max_epochs,

            "patience":
                config.patience,

            **summary
        }

        rows.append(row)

    if not rows:

        print("No completed semantic experiments.")

        return

    dataframe = pd.DataFrame(rows)

    # Ranking rule:
    # 1. Highest VAL Mean IoU
    # 2. Lowest VAL Cross Entropy Loss
    # 3. Shortest training time
    # 4. Trial number

    dataframe = dataframe.sort_values(

        by=[

            "best_val_mean_iou",

            "best_val_loss",

            "training_time_s",

            "trial"
        ],

        ascending=[

            False,

            True,

            True,

            True
        ]

    ).reset_index(drop=True)

    dataframe.insert(

        0,

        "rank",

        range(1, len(dataframe) + 1)
    )

    COMPARISON_DIR.mkdir(

        parents=True,

        exist_ok=True
    )

    comparison_path = (

        COMPARISON_DIR
        / "semantic_trial_results.csv"
    )

    dataframe.to_csv(

        comparison_path,

        index=False
    )

    display = dataframe[[

        "rank",

        "trial",

        "learning_rate",

        "best_epoch",

        "epochs_completed",

        "best_val_mean_iou",

        "best_val_pet_iou",

        "best_val_background_iou",

        "best_val_border_iou",

        "best_val_pixel_accuracy",

        "training_time_s"

    ]].copy()

    percentage_columns = [

        "best_val_mean_iou",

        "best_val_pet_iou",

        "best_val_background_iou",

        "best_val_border_iou",

        "best_val_pixel_accuracy"
    ]

    for column in percentage_columns:

        display[column] *= 100

    print("\n========================================")

    print("SEMANTIC TRIAL COMPARISON")

    print("========================================")

    print(

        display.to_string(

            index=False,

            float_format=lambda x: f"{x:.4f}"
        )
    )

    print(

        f"\nCompleted trials: "

        f"{len(dataframe)}/{len(TRIAL_CONFIGS)}"
    )

    print("Comparison saved:", comparison_path)

    # Do not finalize model selection before all trials finish.

    if len(dataframe) != len(TRIAL_CONFIGS):

        print(

            "\nModel selection is provisional. "

            "Complete all official trials first."
        )

        return

    best = dataframe.iloc[0]

    best_path = (

        COMPARISON_DIR
        / "best_semantic_configuration.csv"
    )

    dataframe.iloc[[0]].to_csv(

        best_path,

        index=False
    )

    print("\n========================================")

    print("FINAL SELECTED SEMANTIC CONFIGURATION")

    print("========================================")

    print("Best trial:", int(best["trial"]))

    print("Best run:", best["run_name"])

    print("Learning rate:", best["learning_rate"])

    print("Batch size:", int(best["batch_size"]))

    print("Best epoch:", int(best["best_epoch"]))

    print(

        f"Best VAL mIoU: "

        f"{100 * best['best_val_mean_iou']:.2f}%"
    )

    print(

        f"VAL Pet IoU: "

        f"{100 * best['best_val_pet_iou']:.2f}%"
    )

    print(

        f"VAL Background IoU: "

        f"{100 * best['best_val_background_iou']:.2f}%"
    )

    print(

        f"VAL Border IoU: "

        f"{100 * best['best_val_border_iou']:.2f}%"
    )

    print(

        f"VAL Pixel Accuracy: "

        f"{100 * best['best_val_pixel_accuracy']:.2f}%"
    )

    print("Best checkpoint:", best["checkpoint_path"])

    print("Selected configuration saved:", best_path)

    print("TEST evaluation performed: NO")

    print("\nALL OFFICIAL SEMANTIC TRIALS COMPLETED")


# ============================================================
# 7. Command line interface
# ============================================================

def main():

    parser = argparse.ArgumentParser(

        description="Official semantic segmentation trials"
    )

    group = parser.add_mutually_exclusive_group(

        required=True
    )

    group.add_argument(

        "--trial",

        type=int,

        choices=sorted(TRIAL_CONFIGS)
    )

    group.add_argument(

        "--all",

        action="store_true"
    )

    group.add_argument(

        "--compare",

        action="store_true"
    )

    args = parser.parse_args()

    if args.compare:

        compare_experiments()

        return

    if args.all:

        trials = sorted(TRIAL_CONFIGS)

    else:

        trials = [args.trial]

    for trial in trials:

        run_experiment(trial)

        compare_experiments()


if __name__ == "__main__":

    main()
