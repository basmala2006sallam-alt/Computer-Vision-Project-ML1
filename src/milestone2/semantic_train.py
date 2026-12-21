
import time
from pathlib import Path
from dataclasses import asdict

import pandas as pd
import torch
import torch.nn as nn

from src.milestone2.datasets import PROJECT_ROOT

from src.milestone2.semantic_config import (
    SemanticConfig
)

from src.milestone2.semantic_dataset import (
    get_semantic_dataloader
)

from src.milestone2.semantic_model import (
    build_semantic_model,
    count_semantic_parameters,
    set_frozen_encoder_eval
)

from src.milestone2.semantic_metrics import (
    SemanticMetrics
)

from src.milestone2.train import set_seed


# ============================================================
# 1. GPU synchronization
# ============================================================

def synchronize(device):

    if device.type == "cuda":

        torch.cuda.synchronize(device)


# ============================================================
# 2. Train or evaluate one complete epoch
# ============================================================

def run_semantic_epoch(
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

        set_frozen_encoder_eval(model)

    else:

        model.eval()

    metrics = SemanticMetrics(
        num_classes=3,
        device=device
    )

    total_loss = 0.0

    total_pixels = 0

    synchronize(device)

    start_time = time.perf_counter()

    # --------------------------------------------------------
    # Process all batches
    # --------------------------------------------------------

    for images, masks in loader:

        images = images.to(
            device,
            non_blocking=True
        )

        masks = masks.to(
            device,
            non_blocking=True
        )

        if training:

            optimizer.zero_grad(
                set_to_none=True
            )

        # ----------------------------------------------------
        # Forward pass and loss
        # ----------------------------------------------------

        with torch.set_grad_enabled(training):

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_amp
            ):

                logits = model(images)

                loss = criterion(
                    logits,
                    masks
                )

            expected_shape = (
                images.shape[0],
                3,
                masks.shape[1],
                masks.shape[2]
            )

            if logits.shape != expected_shape:

                raise RuntimeError(
                    f"Invalid output shape: {logits.shape}"
                )

            if not torch.isfinite(loss).item():

                raise RuntimeError(
                    "Non-finite segmentation loss detected."
                )

            # ------------------------------------------------
            # Backpropagation and optimizer step
            # ------------------------------------------------

            if training:

                if use_amp:

                    scaler.scale(loss).backward()

                    scaler.step(optimizer)

                    scaler.update()

                else:

                    loss.backward()

                    optimizer.step()

        # ----------------------------------------------------
        # Accumulate pixel-weighted loss
        # ----------------------------------------------------

        number_of_pixels = masks.numel()

        total_loss += (
            loss.item() * number_of_pixels
        )

        total_pixels += number_of_pixels

        # ----------------------------------------------------
        # Accumulate confusion matrix
        # ----------------------------------------------------

        with torch.no_grad():

            metrics.update(
                logits.detach(),
                masks
            )

    synchronize(device)

    elapsed = (
        time.perf_counter() - start_time
    )

    if total_pixels == 0:

        raise RuntimeError(
            "Empty segmentation DataLoader."
        )

    results = metrics.compute()

    assert results["total_pixels"] == total_pixels

    results["loss"] = (
        total_loss / total_pixels
    )

    results["epoch_time_s"] = elapsed

    results["confusion_matrix"] = (
        metrics.get_confusion_matrix()
    )

    return results


# ============================================================
# 3. Validate configuration
# ============================================================

def validate_config(config):

    if config.model_name != "unet_resnet34":

        raise ValueError("Unsupported model.")

    if config.num_classes != 3:

        raise ValueError(
            "Semantic segmentation requires 3 classes."
        )

    if config.image_size != 256:

        raise ValueError(
            "Image size must be 256."
        )

    if config.learning_rate <= 0:

        raise ValueError("Invalid learning rate.")

    if config.weight_decay < 0:

        raise ValueError("Invalid weight decay.")

    if config.batch_size < 1:

        raise ValueError("Invalid batch size.")

    if config.max_epochs < 1:

        raise ValueError("Invalid maximum epochs.")

    if config.patience < 1:

        raise ValueError("Invalid patience.")


# ============================================================
# 4. Train semantic segmentation model
# ============================================================

def fit_semantic(
    config,
    run_name,
    train_loader=None,
    val_loader=None,
    output_root=None
):

    validate_config(config)

    set_seed(config.seed)

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA GPU is required for semantic training."
        )

    device = torch.device("cuda")

    use_amp = (
        config.mixed_precision
        and device.type == "cuda"
    )

    # --------------------------------------------------------
    # Results and checkpoint directories
    # --------------------------------------------------------

    root = (
        PROJECT_ROOT
        if output_root is None
        else Path(output_root)
    )

    results_dir = (
        root
        / "results"
        / "milestone2"
        / "semantic_segmentation"
        / run_name
    )

    checkpoint_dir = (
        root
        / "checkpoints"
        / "milestone2"
        / "semantic_segmentation"
        / run_name
    )

    if (
        results_dir.exists()
        or checkpoint_dir.exists()
    ):

        raise FileExistsError(
            f"Run already exists: {run_name}"
        )

    # --------------------------------------------------------
    # Build U-Net
    # --------------------------------------------------------

    model = build_semantic_model(
        num_classes=config.num_classes,
        pretrained=config.pretrained,
        freeze_encoder=config.freeze_encoder
    )

    model = model.to(device)

    counts = count_semantic_parameters(model)

    # --------------------------------------------------------
    # Load TRAIN and VAL datasets
    # --------------------------------------------------------

    if train_loader is None:

        train_loader = get_semantic_dataloader(
            split="train",
            batch_size=config.batch_size,
            num_workers=config.num_workers,
            seed=config.seed
        )

    if val_loader is None:

        val_loader = get_semantic_dataloader(
            split="val",
            batch_size=config.batch_size,
            num_workers=config.num_workers,
            seed=config.seed
        )

    # --------------------------------------------------------
    # Loss, optimizer and mixed precision
    # --------------------------------------------------------

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(

        [
            parameter
            for parameter in model.parameters()
            if parameter.requires_grad
        ],

        lr=config.learning_rate,

        weight_decay=config.weight_decay
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp
    )

    # --------------------------------------------------------
    # Create output files
    # --------------------------------------------------------

    results_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    config_path = results_dir / "config.csv"

    history_path = results_dir / "history.csv"

    summary_path = results_dir / "summary.csv"

    checkpoint_path = (
        checkpoint_dir / "best_model.pth"
    )

    pd.DataFrame([
        asdict(config)
    ]).to_csv(
        config_path,
        index=False
    )

    # --------------------------------------------------------
    # Print training configuration
    # --------------------------------------------------------

    print("\n========================================")
    print("SEMANTIC SEGMENTATION TRAINING")
    print("========================================")

    print("Run:", run_name)

    print("Model:", config.model_name)

    print("GPU:", torch.cuda.get_device_name(0))

    print("Mixed precision:", use_amp)

    print("TRAIN images:", len(train_loader.dataset))

    print("VAL images:", len(val_loader.dataset))

    print("Batch size:", config.batch_size)

    print("Learning rate:", config.learning_rate)

    print("Weight decay:", config.weight_decay)

    print("Maximum epochs:", config.max_epochs)

    print("Patience:", config.patience)

    print("Encoder frozen:", config.freeze_encoder)

    print("Total parameters:", counts["total"])

    print("Trainable parameters:", counts["trainable"])

    print("Frozen parameters:", counts["frozen"])

    # --------------------------------------------------------
    # Training state
    # --------------------------------------------------------

    best_val_miou = -float("inf")

    best_epoch = 0

    best_val_results = None

    epochs_without_improvement = 0

    history = []

    torch.cuda.reset_peak_memory_stats()

    synchronize(device)

    training_start = time.perf_counter()

    # ========================================================
    # Main training loop
    # ========================================================

    for epoch in range(
        1,
        config.max_epochs + 1
    ):

        # ----------------------------------------------------
        # TRAIN
        # ----------------------------------------------------

        train_results = run_semantic_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            device=device,
            optimizer=optimizer,
            scaler=scaler,
            use_amp=use_amp
        )

        # ----------------------------------------------------
        # VAL
        # ----------------------------------------------------

        val_results = run_semantic_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            optimizer=None,
            scaler=None,
            use_amp=use_amp
        )

        epoch_time = (
            train_results["epoch_time_s"]
            + val_results["epoch_time_s"]
        )

        # ----------------------------------------------------
        # Save epoch history
        # ----------------------------------------------------

        record = {

            "epoch": epoch,

            "train_loss":
                train_results["loss"],

            "val_loss":
                val_results["loss"],

            "train_mean_iou":
                train_results["mean_iou"],

            "val_mean_iou":
                val_results["mean_iou"],

            "train_pet_iou":
                train_results["pet_iou"],

            "val_pet_iou":
                val_results["pet_iou"],

            "train_background_iou":
                train_results["background_iou"],

            "val_background_iou":
                val_results["background_iou"],

            "train_border_iou":
                train_results["border_iou"],

            "val_border_iou":
                val_results["border_iou"],

            "train_pixel_accuracy":
                train_results["pixel_accuracy"],

            "val_pixel_accuracy":
                val_results["pixel_accuracy"],

            "train_time_s":
                train_results["epoch_time_s"],

            "val_time_s":
                val_results["epoch_time_s"],

            "epoch_time_s": epoch_time
        }

        history.append(record)

        pd.DataFrame(history).to_csv(
            history_path,
            index=False
        )

        # ----------------------------------------------------
        # Print epoch results
        # ----------------------------------------------------

        print(
            f"Epoch {epoch:02d}/{config.max_epochs} | "
            f"TRAIN Loss: {train_results['loss']:.4f} | "
            f"TRAIN mIoU: "
            f"{100 * train_results['mean_iou']:.2f}% | "
            f"VAL Loss: {val_results['loss']:.4f} | "
            f"VAL mIoU: "
            f"{100 * val_results['mean_iou']:.2f}% | "
            f"Time: {epoch_time:.1f}s"
        )

        print(
            f"VAL Pet IoU: "
            f"{100 * val_results['pet_iou']:.2f}% | "
            f"Background IoU: "
            f"{100 * val_results['background_iou']:.2f}% | "
            f"Border IoU: "
            f"{100 * val_results['border_iou']:.2f}% | "
            f"Pixel Acc: "
            f"{100 * val_results['pixel_accuracy']:.2f}%"
        )

        # ----------------------------------------------------
        # Save best checkpoint based on VAL mIoU
        # ----------------------------------------------------

        current_val_miou = val_results["mean_iou"]

        if current_val_miou > best_val_miou:

            best_val_miou = current_val_miou

            best_epoch = epoch

            best_val_results = {
                key: value
                for key, value in val_results.items()
                if key != "confusion_matrix"
            }

            epochs_without_improvement = 0

            checkpoint = {

                "epoch": epoch,

                "model_state_dict":
                    model.state_dict(),

                "config": asdict(config),

                "val_mean_iou":
                    best_val_miou,

                "val_metrics":
                    best_val_results,

                "val_confusion_matrix":
                    val_results["confusion_matrix"]
            }

            # Write to a temporary file before replacing
            # the previous best checkpoint.

            temporary_path = (
                checkpoint_dir / "best_model.tmp"
            )

            torch.save(
                checkpoint,
                temporary_path
            )

            temporary_path.replace(
                checkpoint_path
            )

            del checkpoint

            print("Best checkpoint saved.")

        else:

            epochs_without_improvement += 1

            print(
                f"No improvement: "
                f"{epochs_without_improvement}"
                f"/{config.patience}"
            )

        # ----------------------------------------------------
        # Early stopping
        # ----------------------------------------------------

        if (
            epochs_without_improvement
            >= config.patience
        ):

            print("Early stopping triggered.")

            break

    # ========================================================
    # Final training summary
    # ========================================================

    synchronize(device)

    training_time = (
        time.perf_counter() - training_start
    )

    if best_val_results is None:

        raise RuntimeError(
            "No valid checkpoint was saved."
        )

    summary = {

        "model": config.model_name,

        "run_name": run_name,

        "best_epoch": best_epoch,

        "epochs_completed": len(history),

        "best_val_mean_iou":
            best_val_miou,

        "best_val_pet_iou":
            best_val_results["pet_iou"],

        "best_val_background_iou":
            best_val_results["background_iou"],

        "best_val_border_iou":
            best_val_results["border_iou"],

        "best_val_pixel_accuracy":
            best_val_results["pixel_accuracy"],

        "best_val_loss":
            best_val_results["loss"],

        "total_parameters":
            counts["total"],

        "trainable_parameters":
            counts["trainable"],

        "frozen_parameters":
            counts["frozen"],

        "training_time_s":
            training_time,

        "checkpoint_size_mib":
            checkpoint_path.stat().st_size / 1024**2,

        "peak_gpu_allocated_mib":
            torch.cuda.max_memory_allocated() / 1024**2,

        "peak_gpu_reserved_mib":
            torch.cuda.max_memory_reserved() / 1024**2,

        "train_images":
            len(train_loader.dataset),

        "val_images":
            len(val_loader.dataset),

        "checkpoint_path":
            str(checkpoint_path)
    }

    pd.DataFrame([
        summary
    ]).to_csv(
        summary_path,
        index=False
    )

    print("\n========== TRAINING SUMMARY ==========")

    print("Best epoch:", best_epoch)

    print(
        f"Best VAL mIoU: "
        f"{100 * best_val_miou:.2f}%"
    )

    print(
        f"Best VAL Pet IoU: "
        f"{100 * summary['best_val_pet_iou']:.2f}%"
    )

    print(
        f"Best VAL Background IoU: "
        f"{100 * summary['best_val_background_iou']:.2f}%"
    )

    print(
        f"Best VAL Border IoU: "
        f"{100 * summary['best_val_border_iou']:.2f}%"
    )

    print(
        f"Best VAL Pixel Accuracy: "
        f"{100 * summary['best_val_pixel_accuracy']:.2f}%"
    )

    print(
        f"Training time: {training_time:.1f}s"
    )

    print("Checkpoint:", checkpoint_path)

    print("Results:", results_dir)

    return summary
