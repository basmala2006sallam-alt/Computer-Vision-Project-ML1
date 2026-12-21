
import argparse
import gc
import itertools
import json
import random

import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, Subset

from src.milestone2.config import ClassificationConfig

from src.milestone2.datasets import (
    PROJECT_ROOT,
    ClassificationDataset
)

from src.milestone2.models import build_convnext_tiny

from src.milestone2.train import (
    fit,
    set_seed,
    run_epoch
)


# ============================================================
# 1. Random search settings
# ============================================================

MODEL_NAME = "convnext_tiny"

NUMBER_OF_TRIALS = 30

SEARCH_SEED = 42

TRAINING_SEED = 42

BASELINE_RUN = "convnext_tiny_trial_04"

SEARCH_SPACE = {
    "learning_rate": [1e-5, 3e-5, 1e-4, 3e-4],
    "batch_size": [4, 8, 16],
    "weight_decay": [1e-5, 1e-4, 1e-3],
    "dropout": [0.0, 0.2, 0.4],
    "unfreeze_stages": [1, 2, "all"]
}


RESULTS_ROOT = (
    PROJECT_ROOT
    / "results"
    / "milestone2"
    / "classification"
)

CHECKPOINTS_ROOT = (
    PROJECT_ROOT
    / "checkpoints"
    / "milestone2"
    / "classification"
)

SEARCH_DIR = (
    PROJECT_ROOT
    / "results"
    / "milestone2"
    / "random_search"
)


# ============================================================
# 2. Generate unique random configurations
# ============================================================

def generate_trials():

    keys = list(SEARCH_SPACE.keys())

    combinations = list(
        itertools.product(
            *SEARCH_SPACE.values()
        )
    )

    candidates = []

    for combination in combinations:

        settings = dict(
            zip(keys, combination)
        )

        # Exclude the eight configurations already tested
        # during the initial ConvNeXt experiments.

        already_tested = (
            settings["batch_size"] == 16
            and settings["weight_decay"] == 1e-4
            and settings["dropout"] == 0.2
            and settings["unfreeze_stages"] in (1, 2)
        )

        if not already_tested:
            candidates.append(settings)

    assert len(combinations) == 324

    assert len(candidates) == 316

    rng = random.Random(SEARCH_SEED)

    selected = rng.sample(
        candidates,
        NUMBER_OF_TRIALS
    )

    trials = []

    for trial_number, settings in enumerate(
        selected,
        start=1
    ):

        trial = {
            "trial": trial_number,
            "run_name": (
                f"convnext_tiny_random_{trial_number:02d}"
            ),
            **settings
        }

        trials.append(trial)

    return trials


# ============================================================
# 3. Save or load the fixed random search plan
# ============================================================

def prepare_search_plan():

    SEARCH_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    plan_path = (
        SEARCH_DIR / "random_search_plan.json"
    )

    expected_trials = generate_trials()

    if plan_path.exists():

        with open(
            plan_path,
            "r",
            encoding="utf-8"
        ) as file:

            trials = json.load(file)

        if trials != expected_trials:

            raise RuntimeError(
                "Existing random search plan differs "
                "from the current configuration."
            )

        print("Existing random search plan loaded.")

    else:

        trials = expected_trials

        with open(
            plan_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                trials,
                file,
                indent=4
            )

        print("New random search plan created.")

    pd.DataFrame(trials).to_csv(
        SEARCH_DIR / "random_search_plan.csv",
        index=False
    )

    return trials


# ============================================================
# 4. Full fine-tuning GPU memory preflight
# ============================================================

def run_preflight():

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is not available"
        )

    print("\n========================================")
    print("FULL FINE-TUNING PREFLIGHT")
    print("========================================")

    config = ClassificationConfig(
        model_name=MODEL_NAME,
        learning_rate=3e-5,
        batch_size=16,
        weight_decay=1e-4,
        dropout=0.2,
        unfreeze_stages="all",
        seed=TRAINING_SEED
    )

    set_seed(config.seed)

    device = torch.device("cuda")

    model = build_convnext_tiny(
        num_classes=config.num_classes,
        unfreeze_stages=config.unfreeze_stages,
        dropout=config.dropout,
        pretrained=True
    ).to(device)

    total_parameters = sum(
        p.numel() for p in model.parameters()
    )

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert total_parameters == trainable_parameters

    print("Total parameters:", total_parameters)
    print("Trainable parameters:", trainable_parameters)
    print("Batch size:", config.batch_size)

    train_dataset = ClassificationDataset("train")
    val_dataset = ClassificationDataset("val")

    generator = torch.Generator().manual_seed(
        config.seed
    )

    train_indices = torch.randperm(
        len(train_dataset),
        generator=generator
    )[:32].tolist()

    val_indices = torch.randperm(
        len(val_dataset),
        generator=generator
    )[:16].tolist()

    train_loader = DataLoader(
        Subset(train_dataset, train_indices),
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        generator=generator
    )

    val_loader = DataLoader(
        Subset(val_dataset, val_indices),
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=True
    )

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    print("\nTesting full fine-tuning TRAIN ...")

    train_metrics = run_epoch(
        model=model,
        loader=train_loader,
        criterion=criterion,
        device=device,
        optimizer=optimizer,
        scaler=scaler,
        use_amp=True
    )

    print("TRAIN loss:", train_metrics["loss"])

    print("\nTesting VAL ...")

    val_metrics = run_epoch(
        model=model,
        loader=val_loader,
        criterion=criterion,
        device=device,
        use_amp=True
    )

    print("VAL loss:", val_metrics["loss"])

    torch.cuda.synchronize()

    allocated = (
        torch.cuda.max_memory_allocated()
        / 1024**2
    )

    reserved = (
        torch.cuda.max_memory_reserved()
        / 1024**2
    )

    total = (
        torch.cuda.get_device_properties(device)
        .total_memory / 1024**2
    )

    print("\n========== GPU MEMORY ==========")

    print(f"Peak allocated: {allocated:.2f} MiB")
    print(f"Peak reserved: {reserved:.2f} MiB")
    print(f"Total GPU memory: {total:.2f} MiB")

    print(
        f"Reserved percentage: "
        f"{100 * reserved / total:.2f}%"
    )

    del model
    del optimizer
    del scaler

    gc.collect()
    torch.cuda.empty_cache()

    print("\n========================================")
    print("FULL FINE-TUNING PREFLIGHT PASSED")
    print("========================================")


# ============================================================
# 5. Check whether a trial is already completed
# ============================================================

def is_completed(run_name):

    result_dir = RESULTS_ROOT / run_name

    checkpoint_dir = CHECKPOINTS_ROOT / run_name

    required_files = [
        result_dir / "config.csv",
        result_dir / "history.csv",
        result_dir / "summary.csv",
        checkpoint_dir / "best_model.pth"
    ]

    return all(
        path.is_file()
        for path in required_files
    )


# ============================================================
# 6. Read saved results
# ============================================================

def read_saved_result(run_name):

    if not is_completed(run_name):

        raise RuntimeError(
            f"Incomplete experiment: {run_name}"
        )

    result_dir = RESULTS_ROOT / run_name

    summary = pd.read_csv(
        result_dir / "summary.csv"
    ).iloc[0].to_dict()

    history = pd.read_csv(
        result_dir / "history.csv"
    )

    configuration = pd.read_csv(
        result_dir / "config.csv"
    ).iloc[0].to_dict()

    best_epoch = int(summary["best_epoch"])

    best_row = history.loc[
        history["epoch"] == best_epoch
    ].iloc[0]

    result = {
        **configuration,
        **summary,
        "run_name": run_name,
        "val_loss_at_best_epoch": float(
            best_row["val_loss"]
        ),
        "train_accuracy_at_best_epoch": float(
            best_row["train_accuracy"]
        )
    }

    return result


# ============================================================
# 7. Run one random search trial
# ============================================================

def run_trial(trial):

    run_name = trial["run_name"]

    print("\n========================================")
    print("OFFICIAL RANDOM SEARCH EXPERIMENT")
    print("========================================")

    print(
        f"Trial: {trial['trial']}/{NUMBER_OF_TRIALS}"
    )

    print("Run name:", run_name)

    # Skip successfully completed runs

    if is_completed(run_name):

        print("Already completed — skipping.")

        return read_saved_result(run_name)

    # Prevent overwriting incomplete experiments

    if (
        (RESULTS_ROOT / run_name).exists()
        or (CHECKPOINTS_ROOT / run_name).exists()
    ):

        raise RuntimeError(
            f"Incomplete run exists: {run_name}. "
            "Archive the incomplete result and checkpoint "
            "directories before restarting this trial."
        )

    config = ClassificationConfig(
        model_name=MODEL_NAME,
        learning_rate=trial["learning_rate"],
        batch_size=trial["batch_size"],
        weight_decay=trial["weight_decay"],
        dropout=trial["dropout"],
        unfreeze_stages=trial["unfreeze_stages"],
        label_smoothing=0.0,
        max_epochs=20,
        patience=5,
        num_workers=0,
        mixed_precision=True,
        pretrained=True,
        seed=TRAINING_SEED
    )

    print("Model:", config.model_name)
    print("Learning rate:", config.learning_rate)
    print("Batch size:", config.batch_size)
    print("Weight decay:", config.weight_decay)
    print("Dropout:", config.dropout)
    print("Unfrozen stages:", config.unfreeze_stages)
    print("Max epochs:", config.max_epochs)
    print("Patience:", config.patience)
    print("Seed:", config.seed)

    # Set the seed before initializing the new head.

    set_seed(config.seed)

    # Start every trial from ImageNet weights.

    model = build_convnext_tiny(
        num_classes=config.num_classes,
        unfreeze_stages=config.unfreeze_stages,
        dropout=config.dropout,
        pretrained=config.pretrained
    )

    fit(
        model=model,
        config=config,
        run_name=run_name
    )

    del model

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return read_saved_result(run_name)


# ============================================================
# 8. Rank results using validation metrics
# ============================================================

def rank_results(results):

    dataframe = pd.DataFrame(results)

    dataframe = dataframe.sort_values(
        by=[
            "best_val_accuracy",
            "val_loss_at_best_epoch",
            "training_time_s",
            "run_name"
        ],
        ascending=[
            False,
            True,
            True,
            True
        ]
    ).reset_index(drop=True)

    return dataframe


# ============================================================
# 9. Save results after every completed trial
# ============================================================

def save_results(results):

    dataframe = rank_results(results)

    dataframe.to_csv(
        SEARCH_DIR / "random_search_results.csv",
        index=False
    )

    best = dataframe.iloc[0]

    print("\n========== SEARCH PROGRESS ==========")

    print(
        f"Completed trials: "
        f"{len(results)}/{NUMBER_OF_TRIALS}"
    )

    print("Best random trial:", best["run_name"])

    print(
        f"Best random VAL accuracy: "
        f"{100 * best['best_val_accuracy']:.2f}%"
    )


# ============================================================
# 10. Select final configuration
# ============================================================

def select_final_configuration(results):

    baseline = read_saved_result(BASELINE_RUN)

    baseline["source"] = "initial_grid_search"

    candidates = [baseline]

    for result in results:

        candidates.append({
            **result,
            "source": "random_search"
        })

    ranked = rank_results(candidates)

    ranked.to_csv(
        SEARCH_DIR / "final_configuration_ranking.csv",
        index=False
    )

    best = ranked.iloc[0]

    best.to_frame().T.to_csv(
        SEARCH_DIR / "best_configuration.csv",
        index=False
    )

    baseline_accuracy = float(
        baseline["best_val_accuracy"]
    )

    final_accuracy = float(
        best["best_val_accuracy"]
    )

    improvement = 100 * (
        final_accuracy - baseline_accuracy
    )

    print("\n========================================")
    print("FINAL RANDOM SEARCH SUMMARY")
    print("========================================")

    print("Completed trials:", len(results))

    print("Baseline:", BASELINE_RUN)

    print(
        f"Baseline VAL accuracy: "
        f"{100 * baseline_accuracy:.2f}%"
    )

    print("Selected run:", best["run_name"])

    print("Source:", best["source"])

    print(
        f"Selected VAL accuracy: "
        f"{100 * final_accuracy:.2f}%"
    )

    print(
        f"Improvement: {improvement:+.2f} "
        "percentage points"
    )

    print("Best epoch:", int(best["best_epoch"]))

    print("Learning rate:", best["learning_rate"])

    print("Batch size:", best["batch_size"])

    print("Weight decay:", best["weight_decay"])

    print("Dropout:", best["dropout"])

    print("Unfrozen stages:", best["unfreeze_stages"])

    print("\nResults directory:")

    print(SEARCH_DIR)

    print("\nRANDOM SEARCH COMPLETED")


# ============================================================
# 11. Run all random search experiments
# ============================================================

def run_random_search():

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is required for this experiment."
        )

    # Verify that the original baseline is available.

    read_saved_result(BASELINE_RUN)

    trials = prepare_search_plan()

    results = []

    print("\n========================================")
    print("CONVNEXT-TINY RANDOM SEARCH")
    print("========================================")

    print("GPU:", torch.cuda.get_device_name(0))

    print("Number of trials:", NUMBER_OF_TRIALS)

    print("Search seed:", SEARCH_SEED)

    print("Training seed:", TRAINING_SEED)

    for trial in trials:

        result = run_trial(trial)

        result["random_trial"] = trial["trial"]

        results.append(result)

        save_results(results)

    select_final_configuration(results)


# ============================================================
# 12. Command-line interface
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="ConvNeXt-Tiny Random Search"
    )

    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Test full fine-tuning GPU memory"
    )

    parser.add_argument(
        "--plan",
        action="store_true",
        help="Generate the random search plan only"
    )

    args = parser.parse_args()

    if args.preflight and args.plan:

        parser.error(
            "Choose either --preflight or --plan"
        )

    if args.preflight:

        run_preflight()

    elif args.plan:

        trials = prepare_search_plan()

        print(
            pd.DataFrame(trials).to_string(
                index=False
            )
        )

        print(
            "\nTotal planned trials:",
            len(trials)
        )

    else:

        run_random_search()


if __name__ == "__main__":

    main()
