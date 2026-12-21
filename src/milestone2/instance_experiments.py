
import argparse
import gc
import math

from dataclasses import asdict

import pandas as pd
import torch

from src.milestone2.datasets import PROJECT_ROOT

from src.milestone2.instance_config import InstanceConfig

from src.milestone2.instance_train import fit_instance


# ============================================================
# 1. Paths
# ============================================================

RESULTS_ROOT = (
    PROJECT_ROOT
    / "results"
    / "milestone2"
    / "instance_segmentation"
)

CHECKPOINTS_ROOT = (
    PROJECT_ROOT
    / "checkpoints"
    / "milestone2"
    / "instance_segmentation"
)

BENCHMARK_PATH = (
    RESULTS_ROOT
    / "gpu_benchmark"
    / "instance_training_benchmark.csv"
)

COMPARISON_DIR = (
    RESULTS_ROOT
    / "trial_comparison"
)

COMPARISON_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. Official Phase A trial configurations
#
# Format:
# resolution, min_size, max_size, stages, batch, accumulation
# ============================================================

PHASE_A = {

    1: ("small", 256, 384, 3, 8, 1),

    2: ("small", 256, 384, 5, 8, 1),

    3: ("medium", 384, 512, 3, 4, 2),

    4: ("medium", 384, 512, 5, 4, 2),

    5: ("large", 512, 768, 3, 1, 8),

    6: ("large", 512, 768, 5, 1, 8),

    7: ("default", 800, 1333, 3, 1, 8),

    8: ("default", 800, 1333, 5, 1, 8)
}


PHASE_B_LEARNING_RATES = {

    9: 3e-5,

    10: 3e-4
}


# ============================================================
# 3. Common protocol
# ============================================================

MAX_EPOCHS = 20

PATIENCE = 5

BASE_LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-4

EFFECTIVE_BATCH_SIZE = 8

SEED = 42

USE_AMP = True


# ============================================================
# 4. Run names
# ============================================================

def get_run_name(trial):

    return f"maskrcnn_resnet50_fpn_trial_{trial:02d}"


# ============================================================
# 5. Verify GPU benchmark evidence
# ============================================================

def verify_benchmark(config, resolution):

    benchmark = pd.read_csv(
        BENCHMARK_PATH
    )

    rows = benchmark.loc[

        (benchmark["resolution"] == resolution)

        & (benchmark["min_size"] == config.min_size)

        & (benchmark["max_size"] == config.max_size)

        & (
            benchmark["trainable_backbone_layers"]
            == config.trainable_backbone_layers
        )

        & (
            benchmark["micro_batch_size"]
            == config.batch_size
        )
    ]

    assert len(rows) == 1

    row = rows.iloc[0]

    assert row["status"] == "PASS"

    assert int(
        row["skipped_optimizer_updates"]
    ) == 0

    assert int(
        row["accumulation_steps"]
    ) == config.gradient_accumulation_steps

    assert (
        config.batch_size
        * config.gradient_accumulation_steps
        == EFFECTIVE_BATCH_SIZE
    )

    print(
        "GPU benchmark verification: PASS"
    )


# ============================================================
# 6. Create Phase A configuration
# ============================================================

def create_phase_a_config(trial):

    if trial not in PHASE_A:

        raise ValueError(
            f"Invalid Phase A trial: {trial}"
        )

    (
        resolution,
        min_size,
        max_size,
        stages,
        batch,
        accumulation

    ) = PHASE_A[trial]

    config = InstanceConfig(

        model_name="maskrcnn_resnet50_fpn",

        num_classes=2,

        pretrained=True,

        min_size=min_size,

        max_size=max_size,

        trainable_backbone_layers=stages,

        learning_rate=BASE_LEARNING_RATE,

        weight_decay=WEIGHT_DECAY,

        batch_size=batch,

        gradient_accumulation_steps=accumulation,

        max_epochs=MAX_EPOCHS,

        patience=PATIENCE,

        num_workers=0,

        mixed_precision=USE_AMP,

        seed=SEED
    )

    return config, resolution


# ============================================================
# 7. Check saved configuration
# ============================================================

def verify_saved_config(saved, config):

    for key, expected in asdict(config).items():

        if key not in saved:

            raise RuntimeError(
                f"Missing config field: {key}"
            )

        actual = saved[key]

        if isinstance(expected, bool):

            if isinstance(actual, str):

                actual = actual.lower() == "true"

            assert bool(actual) == expected, key

        elif isinstance(expected, float):

            assert math.isclose(

                float(actual),

                expected,

                rel_tol=1e-9,

                abs_tol=1e-12

            ), key

        else:

            assert actual == expected, key


# ============================================================
# 8. Load a completed experiment
# ============================================================

def load_completed_trial(
    trial,
    config,
    resolution
):

    run_name = get_run_name(trial)

    results_dir = RESULTS_ROOT / run_name

    checkpoint_dir = CHECKPOINTS_ROOT / run_name

    config_path = results_dir / "config.csv"

    history_path = results_dir / "history.csv"

    summary_path = results_dir / "summary.csv"

    checkpoint_path = checkpoint_dir / "best_model.pth"

    required_files = [

        config_path,

        history_path,

        summary_path,

        checkpoint_path
    ]

    if not results_dir.exists() and not checkpoint_dir.exists():

        return None

    if not all(path.is_file() for path in required_files):

        raise RuntimeError(

            f"Incomplete experiment: {run_name}\n"

            "Existing files have been preserved.\n"

            "Inspect the incomplete run before restarting."
        )

    saved_config = pd.read_csv(
        config_path
    )

    assert len(saved_config) == 1

    verify_saved_config(

        saved_config.iloc[0].to_dict(),

        config
    )

    summary_df = pd.read_csv(
        summary_path
    )

    assert len(summary_df) == 1

    summary = summary_df.iloc[0].to_dict()

    history = pd.read_csv(
        history_path
    )

    assert summary["run_name"] == run_name

    assert int(summary["train_images"]) == 2944

    assert int(summary["val_images"]) == 736

    assert len(history) == int(
        summary["epochs_completed"]
    )

    assert 1 <= len(history) <= config.max_epochs

    assert history["epoch"].tolist() == list(
        range(1, len(history) + 1)
    )

    assert (history["train_images"] == 2944).all()

    assert (history["val_number_of_images"] == 736).all()

    best_index = history["val_mask_ap50_95"].idxmax()

    best_row = history.loc[best_index]

    assert int(best_row["epoch"]) == int(
        summary["best_epoch"]
    )

    assert math.isclose(

        float(best_row["val_mask_ap50_95"]),

        float(summary["best_val_mask_ap50_95"]),

        abs_tol=1e-9
    )

    for metric in [

        "box_ap50",

        "box_ap50_95",

        "mask_ap50",

        "mask_ap50_95"
    ]:

        assert math.isclose(

            float(best_row[f"val_{metric}"]),

            float(summary[f"best_val_{metric}"]),

            abs_tol=1e-9
        )

    summary.update({

        "trial": trial,

        "resolution": resolution,

        "phase": "A" if trial <= 8 else "B",

        "checkpoint_path": str(checkpoint_path)
    })

    return summary


# ============================================================
# 9. Collect completed Phase A trials
# ============================================================

def collect_phase_a():

    records = []

    for trial in PHASE_A:

        config, resolution = create_phase_a_config(
            trial
        )

        summary = load_completed_trial(

            trial,

            config,

            resolution
        )

        if summary is not None:

            records.append(summary)

    return records


# ============================================================
# 10. Rank experiments using VAL only
# ============================================================

def rank_experiments(records):

    if not records:

        return pd.DataFrame()

    dataframe = pd.DataFrame(records)

    dataframe = dataframe.sort_values(

        [

            "best_val_mask_ap50_95",

            "best_val_box_ap50_95",

            "training_time_s",

            "trial"
        ],

        ascending=[False, False, True, True]
    ).reset_index(drop=True)

    dataframe.insert(

        0,

        "rank",

        range(1, len(dataframe) + 1)
    )

    return dataframe


# ============================================================
# 11. Create Phase B configuration
# ============================================================

def create_phase_b_config(trial):

    if trial not in PHASE_B_LEARNING_RATES:

        raise ValueError(
            f"Invalid Phase B trial: {trial}"
        )

    records = collect_phase_a()

    if len(records) != len(PHASE_A):

        raise RuntimeError(
            "Complete all eight Phase A trials first."
        )

    ranked = rank_experiments(records)

    best = ranked.iloc[0]

    base_trial = int(best["trial"])

    config, resolution = create_phase_a_config(
        base_trial
    )

    config.learning_rate = (
        PHASE_B_LEARNING_RATES[trial]
    )

    ranked.head(1).to_csv(

        COMPARISON_DIR
        / "best_phase_a_configuration.csv",

        index=False
    )

    print("Selected Phase A trial:", base_trial)

    return config, resolution


# ============================================================
# 12. Unified configuration function
# ============================================================

def create_config(trial):

    if trial in PHASE_A:

        return create_phase_a_config(trial)

    if trial in PHASE_B_LEARNING_RATES:

        return create_phase_b_config(trial)

    raise ValueError(
        f"Unknown trial: {trial}"
    )


# ============================================================
# 13. Compare all completed experiments
# ============================================================

def compare_experiments():

    records = collect_phase_a()

    phase_a_count = len(records)

    if phase_a_count == len(PHASE_A):

        ranked_a = rank_experiments(records)

        ranked_a.to_csv(

            COMPARISON_DIR
            / "phase_a_trial_results.csv",

            index=False
        )

        ranked_a.head(1).to_csv(

            COMPARISON_DIR
            / "best_phase_a_configuration.csv",

            index=False
        )

        for trial in PHASE_B_LEARNING_RATES:

            config, resolution = create_phase_b_config(
                trial
            )

            summary = load_completed_trial(

                trial,

                config,

                resolution
            )

            if summary is not None:

                records.append(summary)

    if not records:

        print("No completed official trials.")

        return pd.DataFrame()

    ranked = rank_experiments(records)

    ranked.to_csv(

        COMPARISON_DIR
        / "instance_trial_results.csv",

        index=False
    )

    display = ranked[[

        "rank",

        "trial",

        "phase",

        "resolution",

        "trainable_backbone_layers",

        "learning_rate",

        "best_epoch",

        "epochs_completed",

        "best_val_box_ap50",

        "best_val_box_ap50_95",

        "best_val_mask_ap50",

        "best_val_mask_ap50_95",

        "training_time_s"
    ]].copy()

    metric_columns = [

        "best_val_box_ap50",

        "best_val_box_ap50_95",

        "best_val_mask_ap50",

        "best_val_mask_ap50_95"
    ]

    for column in metric_columns:

        display[column] *= 100

    display["learning_rate"] = (

        display["learning_rate"].map(
            lambda x: f"{x:.1e}"
        )
    )

    print("\n========================================")

    print("INSTANCE TRIAL COMPARISON")

    print("AP metrics displayed as percentages")

    print("========================================")

    print(

        display.to_string(

            index=False,

            float_format=lambda x: f"{x:.4f}"
        )
    )

    print(
        f"\nPhase A completed: {phase_a_count}/8"
    )

    print(
        f"Total completed trials: {len(ranked)}/10"
    )

    print(

        f"Total training time: "

        f"{ranked['training_time_s'].sum() / 3600:.2f} hours"
    )

    if len(ranked) == 10:

        selected = ranked.iloc[0]

        selection_path = (

            COMPARISON_DIR
            / "best_instance_configuration.csv"
        )

        ranked.head(1).to_csv(

            selection_path,

            index=False
        )

        print("\n========================================")

        print("FINAL SELECTED INSTANCE CONFIGURATION")

        print("========================================")

        print("Best trial:", int(selected["trial"]))

        print("Best run:", selected["run_name"])

        print("Resolution:", selected["resolution"])

        print("Min size:", int(selected["min_size"]))

        print("Max size:", int(selected["max_size"]))

        print(

            "Trainable stages:",

            int(selected["trainable_backbone_layers"])
        )

        print(

            "Learning rate:",

            f"{selected['learning_rate']:.1e}"
        )

        print("Best epoch:", int(selected["best_epoch"]))

        print(

            f"VAL Box AP50: "

            f"{100 * selected['best_val_box_ap50']:.4f}%"
        )

        print(

            f"VAL Box AP50:95: "

            f"{100 * selected['best_val_box_ap50_95']:.4f}%"
        )

        print(

            f"VAL Mask AP50: "

            f"{100 * selected['best_val_mask_ap50']:.4f}%"
        )

        print(

            f"VAL Mask AP50:95: "

            f"{100 * selected['best_val_mask_ap50_95']:.4f}%"
        )

        print("Checkpoint:", selected["checkpoint_path"])

        print("Selected configuration:", selection_path)

        print("TEST evaluation performed: NO")

        print("\nALL OFFICIAL INSTANCE TRIALS COMPLETED")

    else:

        print(
            "\nFinal model selection pending."
        )

    return ranked


# ============================================================
# 14. Run one official experiment
# ============================================================

def run_experiment(trial):

    config, resolution = create_config(trial)

    run_name = get_run_name(trial)

    completed = load_completed_trial(

        trial,

        config,

        resolution
    )

    if completed is not None:

        print(

            f"\nTrial {trial} already completed. "

            "Skipping."
        )

        return completed

    print("\n========================================")

    print("OFFICIAL INSTANCE SEGMENTATION EXPERIMENT")

    print("========================================")

    print("Trial:", trial)

    print("Run:", run_name)

    print("Resolution:", resolution)

    print("Min / Max:", config.min_size, config.max_size)

    print(

        "Trainable stages:",

        config.trainable_backbone_layers
    )

    print("Micro-batch size:", config.batch_size)

    print(

        "Gradient accumulation:",

        config.gradient_accumulation_steps
    )

    print("Effective batch size:", EFFECTIVE_BATCH_SIZE)

    print("Learning rate:", f"{config.learning_rate:.1e}")

    print("Maximum epochs:", config.max_epochs)

    print("Patience:", config.patience)

    verify_benchmark(

        config,

        resolution
    )

    summary = fit_instance(

        config=config,

        run_name=run_name
    )

    gc.collect()

    torch.cuda.empty_cache()

    compare_experiments()

    return summary


# ============================================================
# 15. Display official plan
# ============================================================

def print_plan():

    rows = []

    for trial in PHASE_A:

        config, resolution = create_phase_a_config(
            trial
        )

        rows.append({

            "trial": trial,

            "resolution": resolution,

            "min_size": config.min_size,

            "max_size": config.max_size,

            "stages": config.trainable_backbone_layers,

            "batch": config.batch_size,

            "accumulation": (
                config.gradient_accumulation_steps
            ),

            "effective_batch": EFFECTIVE_BATCH_SIZE,

            "learning_rate": (
                f"{config.learning_rate:.1e}"
            )
        })

    print("\nOFFICIAL PHASE A PLAN")

    print(pd.DataFrame(rows).to_string(index=False))

    print("\nPhase B:")

    print("Trial 9: Best Phase A configuration, LR=3e-5")

    print("Trial 10: Best Phase A configuration, LR=3e-4")


# ============================================================
# 16. Command-line interface
# ============================================================

def main():

    torch.set_num_threads(4)

    parser = argparse.ArgumentParser()

    group = parser.add_mutually_exclusive_group(
        required=True
    )

    group.add_argument(

        "--trial",

        type=int,

        choices=range(1, 11)
    )

    group.add_argument(

        "--phase-a",

        action="store_true"
    )

    group.add_argument(

        "--phase-b",

        action="store_true"
    )

    group.add_argument(

        "--compare",

        action="store_true"
    )

    group.add_argument(

        "--plan",

        action="store_true"
    )

    args = parser.parse_args()

    if args.plan:

        print_plan()

    elif args.compare:

        compare_experiments()

    elif args.trial is not None:

        run_experiment(args.trial)

    elif args.phase_a:

        for trial in PHASE_A:

            run_experiment(trial)

        compare_experiments()

    elif args.phase_b:

        for trial in PHASE_B_LEARNING_RATES:

            run_experiment(trial)

        compare_experiments()


if __name__ == "__main__":

    main()
