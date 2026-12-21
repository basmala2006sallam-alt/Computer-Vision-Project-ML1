
import random
import time
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .config import ClassificationConfig

from .datasets import (
    PROJECT_ROOT,
    get_classification_dataloader
)

from .models import (
    set_frozen_blocks_eval,
    count_parameters
)


# ============================================================
# 1. Reproducibility
# ============================================================

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# 2. Training and validation epoch
# ============================================================

def run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None,
    scaler=None,
    use_amp=False
):

    training = optimizer is not None

    if training:

        model.train()

        # Prevent frozen blocks from changing their statistics
        set_frozen_blocks_eval(model)

    else:

        model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in loader:

        # Move batch to GPU or CPU
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        # Gradients are enabled only during training
        with torch.set_grad_enabled(training):

            # Mixed precision reduces GPU memory usage
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_amp
            ):

                # Forward pass
                logits = model(images)

                # Calculate classification loss
                loss = criterion(logits, labels)

            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite loss detected")

            if training:

                # Backpropagation and weight update
                if use_amp:

                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()

                else:

                    loss.backward()
                    optimizer.step()

        # Calculate predictions
        predictions = logits.argmax(dim=1)

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size

        total_correct += (
            predictions == labels
        ).sum().item()

        total_samples += batch_size

    if total_samples == 0:
        raise RuntimeError("Empty DataLoader")

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples
    }


# ============================================================
# 3. Complete training procedure
# ============================================================

def fit(
    model,
    config: ClassificationConfig,
    run_name
):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    use_amp = (
        config.mixed_precision
        and device.type == "cuda"
    )

    print(f"Device: {device}")
    print(f"Mixed precision: {use_amp}")

    set_seed(config.seed)

    model = model.to(device)

    parameters = count_parameters(model)

    print(f"Total parameters: {parameters['total']}")
    print(f"Trainable parameters: {parameters['trainable']}")
    print(f"Frozen parameters: {parameters['frozen']}")

    # --------------------------------------------------------
    # DataLoaders
    # --------------------------------------------------------

    train_loader = get_classification_dataloader(
        split="train",
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        seed=config.seed
    )

    val_loader = get_classification_dataloader(
        split="val",
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        seed=config.seed
    )

    # --------------------------------------------------------
    # Loss functions
    # --------------------------------------------------------

    train_criterion = nn.CrossEntropyLoss(
        label_smoothing=config.label_smoothing
    )

    val_criterion = nn.CrossEntropyLoss()

    # --------------------------------------------------------
    # Optimizer: trainable parameters only
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        filter(
            lambda p: p.requires_grad,
            model.parameters()
        ),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp
    )

    # --------------------------------------------------------
    # Output folders
    # --------------------------------------------------------

    results_dir = (
        PROJECT_ROOT
        / "results"
        / "milestone2"
        / "classification"
        / run_name
    )

    checkpoint_dir = (
        PROJECT_ROOT
        / "checkpoints"
        / "milestone2"
        / "classification"
        / run_name
    )

    # Avoid accidentally overwriting previous experiments
    if results_dir.exists() or checkpoint_dir.exists():
        raise FileExistsError(
            f"Experiment already exists: {run_name}"
        )

    results_dir.mkdir(parents=True)
    checkpoint_dir.mkdir(parents=True)

    checkpoint_path = checkpoint_dir / "best_model.pth"
    history_path = results_dir / "history.csv"

    # Save experiment configuration
    pd.DataFrame(
        [asdict(config)]
    ).to_csv(
        results_dir / "config.csv",
        index=False
    )

    # --------------------------------------------------------
    # Early stopping initialization
    # --------------------------------------------------------

    best_val_accuracy = -float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    history = []

    start_time = time.perf_counter()

    # --------------------------------------------------------
    # Epoch loop
    # --------------------------------------------------------

    for epoch in range(1, config.max_epochs + 1):

        epoch_start = time.perf_counter()

        # TRAIN
        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            criterion=train_criterion,
            device=device,
            optimizer=optimizer,
            scaler=scaler,
            use_amp=use_amp
        )

        # VALIDATION
        val_metrics = run_epoch(
            model=model,
            loader=val_loader,
            criterion=val_criterion,
            device=device,
            use_amp=use_amp
        )

        if device.type == "cuda":
            torch.cuda.synchronize()

        epoch_time = time.perf_counter() - epoch_start

        record = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "epoch_time_s": epoch_time
        }

        history.append(record)

        pd.DataFrame(history).to_csv(
            history_path,
            index=False
        )

        print(
            f"Epoch {epoch:02d}/{config.max_epochs} | "
            f"TRAIN Loss: {train_metrics['loss']:.4f} | "
            f"TRAIN Acc: {train_metrics['accuracy']:.2%} | "
            f"VAL Loss: {val_metrics['loss']:.4f} | "
            f"VAL Acc: {val_metrics['accuracy']:.2%} | "
            f"Time: {epoch_time:.1f}s"
        )

        # ----------------------------------------------------
        # Save best model using VAL accuracy
        # ----------------------------------------------------

        if val_metrics["accuracy"] > best_val_accuracy:

            best_val_accuracy = val_metrics["accuracy"]

            best_epoch = epoch

            epochs_without_improvement = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "config": asdict(config),
                    "val_accuracy": best_val_accuracy
                },
                checkpoint_path
            )

            print("Best checkpoint saved.")

        else:

            epochs_without_improvement += 1

            print(
                "No improvement: "
                f"{epochs_without_improvement}/"
                f"{config.patience}"
            )

        # ----------------------------------------------------
        # Early stopping
        # ----------------------------------------------------

        if epochs_without_improvement >= config.patience:

            print("Early stopping triggered.")

            break

    total_training_time = (
        time.perf_counter() - start_time
    )

    # --------------------------------------------------------
    # Save experiment summary
    # --------------------------------------------------------

    summary = {

        "model": config.model_name,
        "run_name": run_name,

        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_accuracy,
        "epochs_completed": len(history),

        "total_parameters": parameters["total"],
        "trainable_parameters": parameters["trainable"],
        "frozen_parameters": parameters["frozen"],

        "training_time_s": total_training_time,

        "checkpoint_size_mb":
            checkpoint_path.stat().st_size / (1024 ** 2),

        "checkpoint_path": str(checkpoint_path)
    }

    pd.DataFrame([summary]).to_csv(
        results_dir / "summary.csv",
        index=False
    )

    print("\n========== TRAINING SUMMARY ==========")
    print(f"Best epoch: {best_epoch}")
    print(f"Best VAL accuracy: {best_val_accuracy:.2%}")
    print(f"Training time: {total_training_time:.1f}s")
    print(f"Checkpoint: {checkpoint_path}")

    return summary
