
import math
import time

from pathlib import Path
from dataclasses import asdict
from itertools import islice

import pandas as pd
import torch

from src.milestone2.datasets import PROJECT_ROOT

from src.milestone2.instance_config import (
    InstanceConfig
)

from src.milestone2.instance_dataset import (
    get_instance_dataloader
)

from src.milestone2.instance_model import (
    build_instance_model,
    count_instance_parameters,
    move_targets_to_device,
    validate_model_config
)

from src.milestone2.instance_validation import (
    evaluate_instance
)

from src.milestone2.train import set_seed


# ============================================================
# 1. Loss components
# ============================================================

LOSS_NAMES = [

    "loss_classifier",

    "loss_box_reg",

    "loss_mask",

    "loss_objectness",

    "loss_rpn_box_reg"
]


# ============================================================
# 2. Validate training configuration
# ============================================================

def validate_config(config):

    if config.model_name != "maskrcnn_resnet50_fpn":

        raise ValueError("Unsupported model.")

    validate_model_config(

        config.num_classes,

        config.min_size,

        config.max_size,

        config.trainable_backbone_layers
    )

    if config.trainable_backbone_layers not in [3, 5]:

        raise ValueError(
            "Official experiments use 3 or 5 trainable stages."
        )

    if not config.pretrained:

        raise ValueError(
            "Training requires COCO pretrained weights."
        )

    if config.learning_rate <= 0:

        raise ValueError("Invalid learning rate.")

    if config.weight_decay < 0:

        raise ValueError("Invalid weight decay.")

    if config.batch_size < 1:

        raise ValueError("Invalid batch size.")

    if config.gradient_accumulation_steps < 1:

        raise ValueError(
            "Invalid gradient accumulation steps."
        )

    if config.max_epochs < 1:

        raise ValueError("Invalid epoch budget.")

    if config.patience < 1:

        raise ValueError("Invalid patience.")


# ============================================================
# 3. Train one epoch
# ============================================================

def train_instance_epoch(
    model,
    loader,
    optimizer,
    scaler,
    device,
    accumulation_steps=1,
    use_amp=True,
    verbose=True
):

    model.train()

    loss_sums = {

        name: 0.0

        for name in LOSS_NAMES
    }

    total_loss_sum = 0.0

    processed_images = 0

    processed_batches = 0

    optimizer_updates = 0

    skipped_updates = 0

    expected_images = len(loader.dataset)

    iterator = iter(loader)

    if device.type == "cuda":

        torch.cuda.synchronize()

    start = time.perf_counter()

    # --------------------------------------------------------
    # Process groups of micro-batches.
    # --------------------------------------------------------

    while True:

        group = list(

            islice(
                iterator,
                accumulation_steps
            )
        )

        if not group:

            break

        group_image_count = sum(

            len(images)

            for images, _ in group
        )

        optimizer.zero_grad(set_to_none=True)

        # ----------------------------------------------------
        # Accumulate gradients from each micro-batch.
        # ----------------------------------------------------

        for images, targets in group:

            batch_size = len(images)

            images = [

                image.to(
                    device,
                    non_blocking=True
                )

                for image in images
            ]

            targets = move_targets_to_device(

                targets,

                device
            )

            with torch.autocast(

                device_type=device.type,

                dtype=torch.float16,

                enabled=use_amp
            ):

                losses = model(

                    images,

                    targets
                )

                if set(losses.keys()) != set(LOSS_NAMES):

                    raise RuntimeError(
                        "Unexpected Mask R-CNN losses."
                    )

                total_loss = sum(

                    value.float()

                    for value in losses.values()
                )

            if not torch.isfinite(total_loss).item():

                raise RuntimeError(
                    "Non-finite training loss."
                )

            # Weight the contribution by the actual number
            # of images, including the final partial group.

            scaled_loss = (

                total_loss

                * batch_size

                / group_image_count
            )

            if use_amp:

                scaler.scale(
                    scaled_loss
                ).backward()

            else:

                scaled_loss.backward()

            # ------------------------------------------------
            # Accumulate training loss statistics.
            # ------------------------------------------------

            total_loss_sum += (

                total_loss.item() * batch_size
            )

            for name in LOSS_NAMES:

                loss_sums[name] += (

                    losses[name].item() * batch_size
                )

            processed_images += batch_size

            processed_batches += 1

            if verbose and (

                processed_batches % 100 == 0

                or processed_images == expected_images
            ):

                average_loss = (

                    total_loss_sum / processed_images
                )

                print(

                    f"TRAIN: "

                    f"{processed_images}/{expected_images} "

                    f"| Loss: {average_loss:.4f}",

                    flush=True
                )

            del images
            del targets
            del losses
            del total_loss
            del scaled_loss

        # ----------------------------------------------------
        # Update model weights once per accumulation group.
        # ----------------------------------------------------

        if use_amp:

            old_scale = scaler.get_scale()

            scaler.step(optimizer)

            scaler.update()

            new_scale = scaler.get_scale()

            if new_scale < old_scale:

                skipped_updates += 1

            else:

                optimizer_updates += 1

        else:

            parameters = [

                p

                for p in model.parameters()

                if p.grad is not None
            ]

            torch.nn.utils.clip_grad_norm_(

                parameters,

                max_norm=float("inf"),

                error_if_nonfinite=True
            )

            optimizer.step()

            optimizer_updates += 1

        optimizer.zero_grad(set_to_none=True)

        del group

    # --------------------------------------------------------
    # Final epoch statistics.
    # --------------------------------------------------------

    if device.type == "cuda":

        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    if processed_images == 0:

        raise RuntimeError(
            "Empty training DataLoader."
        )

    if optimizer_updates == 0:

        raise RuntimeError(
            "No successful optimizer updates."
        )

    assert processed_images == expected_images

    results = {

        "train_loss":

            total_loss_sum / processed_images,

        "train_images":

            processed_images,

        "train_batches":

            processed_batches,

        "optimizer_updates":

            optimizer_updates,

        "skipped_optimizer_updates":

            skipped_updates,

        "train_time_s":

            elapsed,

        "train_images_per_second":

            processed_images / elapsed
    }

    for name in LOSS_NAMES:

        results[f"train_{name}"] = (

            loss_sums[name] / processed_images
        )

    return results


# ============================================================
# 4. Complete instance segmentation training
# ============================================================

def fit_instance(
    config,
    run_name,
    train_loader=None,
    val_loader=None,
    output_root=None
):

    validate_config(config)

    set_seed(config.seed)

    if not torch.cuda.is_available():

        raise RuntimeError("CUDA GPU is required.")

    device = torch.device("cuda")

    use_amp = config.mixed_precision

    root = (

        PROJECT_ROOT

        if output_root is None

        else Path(output_root)
    )

    # --------------------------------------------------------
    # Output directories.
    # --------------------------------------------------------

    results_dir = (

        root

        / "results"

        / "milestone2"

        / "instance_segmentation"

        / run_name
    )

    checkpoint_dir = (

        root

        / "checkpoints"

        / "milestone2"

        / "instance_segmentation"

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
    # Build model.
    # --------------------------------------------------------

    model = build_instance_model(

        num_classes=config.num_classes,

        pretrained=config.pretrained,

        trainable_backbone_layers=(
            config.trainable_backbone_layers
        ),

        min_size=config.min_size,

        max_size=config.max_size
    )

    model = model.to(device)

    counts = count_instance_parameters(model)

    # --------------------------------------------------------
    # TRAIN and VAL loaders.
    # --------------------------------------------------------

    if train_loader is None:

        train_loader = get_instance_dataloader(

            split="train",

            batch_size=config.batch_size,

            num_workers=config.num_workers,

            seed=config.seed,

            image_size=None
        )

    if val_loader is None:

        val_loader = get_instance_dataloader(

            split="val",

            batch_size=1,

            num_workers=config.num_workers,

            seed=config.seed,

            image_size=None
        )

    # --------------------------------------------------------
    # Optimizer and mixed precision.
    # --------------------------------------------------------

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

        enabled=use_amp,

        init_scale=1024.0
    )

    # --------------------------------------------------------
    # Create result files.
    # --------------------------------------------------------

    results_dir.mkdir(

        parents=True,

        exist_ok=False
    )

    checkpoint_dir.mkdir(

        parents=True,

        exist_ok=False
    )

    checkpoint_path = (

        checkpoint_dir / "best_model.pth"
    )

    history_path = (

        results_dir / "history.csv"
    )

    summary_path = (

        results_dir / "summary.csv"
    )

    pd.DataFrame([

        asdict(config)

    ]).to_csv(

        results_dir / "config.csv",

        index=False
    )

    effective_batch_size = (

        config.batch_size

        * config.gradient_accumulation_steps
    )

    print("\n========================================")

    print("INSTANCE SEGMENTATION TRAINING")

    print("========================================")

    print("Run:", run_name)

    print("Model:", config.model_name)

    print("GPU:", torch.cuda.get_device_name(0))

    print("TRAIN images:", len(train_loader.dataset))

    print("VAL images:", len(val_loader.dataset))

    print("Minimum image size:", config.min_size)

    print("Maximum image size:", config.max_size)

    print(

        "Trainable backbone stages:",

        config.trainable_backbone_layers
    )

    print("Micro-batch size:", config.batch_size)

    print(

        "Gradient accumulation steps:",

        config.gradient_accumulation_steps
    )

    print("Effective batch size:", effective_batch_size)

    print("Learning rate:", config.learning_rate)

    print("Maximum epochs:", config.max_epochs)

    print("Patience:", config.patience)

    print("Mixed precision:", use_amp)

    print("Total parameters:", counts["total"])

    print("Trainable parameters:", counts["trainable"])

    print("Frozen parameters:", counts["frozen"])

    # --------------------------------------------------------
    # Training state.
    # --------------------------------------------------------

    best_val_ap = -float("inf")

    best_epoch = 0

    best_val_results = None

    epochs_without_improvement = 0

    history = []

    torch.cuda.reset_peak_memory_stats()

    torch.cuda.synchronize()

    start_training = time.perf_counter()

    # ========================================================
    # Main training loop
    # ========================================================

    for epoch in range(

        1,

        config.max_epochs + 1
    ):

        print(

            f"\n========== EPOCH "
            f"{epoch}/{config.max_epochs} ==========",

            flush=True
        )

        # ----------------------------------------------------
        # TRAIN
        # ----------------------------------------------------

        train_results = train_instance_epoch(

            model=model,

            loader=train_loader,

            optimizer=optimizer,

            scaler=scaler,

            device=device,

            accumulation_steps=(
                config.gradient_accumulation_steps
            ),

            use_amp=use_amp
        )

        # ----------------------------------------------------
        # VAL
        # ----------------------------------------------------

        val_results = evaluate_instance(

            model=model,

            loader=val_loader,

            device=device,

            use_amp=use_amp,

            verbose=True
        )

        current_val_ap = (

            val_results["mask_ap50_95"]
        )

        if not math.isfinite(current_val_ap):

            raise RuntimeError(

                "Non-finite validation AP."
            )

        # ----------------------------------------------------
        # Save epoch results.
        # ----------------------------------------------------

        record = {

            "epoch": epoch,

            **train_results,

            **{

                f"val_{key}": value

                for key, value in val_results.items()

                if key != "val_time_s"
            },

            "val_time_s":

                val_results["val_time_s"],

            "epoch_time_s":

                train_results["train_time_s"]

                + val_results["val_time_s"]
        }

        history.append(record)

        pd.DataFrame(history).to_csv(

            history_path,

            index=False
        )

        print(

            f"\nEpoch {epoch:02d}/{config.max_epochs}"

            f" | TRAIN Loss: "
            f"{train_results['train_loss']:.4f}"

            f" | Time: "
            f"{record['epoch_time_s']:.1f}s"
        )

        print(

            f"VAL Box AP50: "

            f"{100 * val_results['box_ap50']:.2f}%"

            f" | Box AP50:95: "

            f"{100 * val_results['box_ap50_95']:.2f}%"
        )

        print(

            f"VAL Mask AP50: "

            f"{100 * val_results['mask_ap50']:.2f}%"

            f" | Mask AP50:95: "

            f"{100 * current_val_ap:.2f}%"
        )

        print(

            "Optimizer updates:",

            train_results["optimizer_updates"]
        )

        print(

            "Skipped AMP updates:",

            train_results["skipped_optimizer_updates"]
        )

        # ----------------------------------------------------
        # Best checkpoint selection.
        #
        # Strict improvement in VAL Mask AP50:95.
        # ----------------------------------------------------

        if current_val_ap > best_val_ap:

            best_val_ap = current_val_ap

            best_epoch = epoch

            best_val_results = val_results.copy()

            epochs_without_improvement = 0

            checkpoint = {

                "epoch": epoch,

                "model_state_dict":

                    model.state_dict(),

                "config":

                    asdict(config),

                "val_mask_ap50_95":

                    best_val_ap,

                "val_metrics":

                    best_val_results
            }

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
        # Early stopping.
        # ----------------------------------------------------

        if (

            epochs_without_improvement

            >= config.patience
        ):

            print("Early stopping triggered.")

            break

    # ========================================================
    # Final experiment summary
    # ========================================================

    torch.cuda.synchronize()

    training_time = (

        time.perf_counter()

        - start_training
    )

    if best_val_results is None:

        raise RuntimeError(

            "No valid best checkpoint saved."
        )

    summary = {

        "model":

            config.model_name,

        "run_name":

            run_name,

        "best_epoch":

            best_epoch,

        "epochs_completed":

            len(history),

        "min_size":

            config.min_size,

        "max_size":

            config.max_size,

        "trainable_backbone_layers":

            config.trainable_backbone_layers,

        "learning_rate":

            config.learning_rate,

        "batch_size":

            config.batch_size,

        "gradient_accumulation_steps":

            config.gradient_accumulation_steps,

        "effective_batch_size":

            effective_batch_size,

        "best_val_box_ap50":

            best_val_results["box_ap50"],

        "best_val_box_ap50_95":

            best_val_results["box_ap50_95"],

        "best_val_mask_ap50":

            best_val_results["mask_ap50"],

        "best_val_mask_ap50_95":

            best_val_ap,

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

        "total_optimizer_updates":

            sum(

                row["optimizer_updates"]

                for row in history
            ),

        "total_skipped_optimizer_updates":

            sum(

                row["skipped_optimizer_updates"]

                for row in history
            ),

        "train_images":

            len(train_loader.dataset),

        "val_images":

            len(val_loader.dataset),

        "mixed_precision":

            use_amp,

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

    print("Epochs completed:", len(history))

    print(

        f"Best VAL Box AP50: "

        f"{100 * summary['best_val_box_ap50']:.4f}%"
    )

    print(

        f"Best VAL Box AP50:95: "

        f"{100 * summary['best_val_box_ap50_95']:.4f}%"
    )

    print(

        f"Best VAL Mask AP50: "

        f"{100 * summary['best_val_mask_ap50']:.4f}%"
    )

    print(

        f"Best VAL Mask AP50:95: "

        f"{100 * best_val_ap:.4f}%"
    )

    print(f"Training time: {training_time:.2f}s")

    print("Checkpoint:", checkpoint_path)

    print("Results:", results_dir)

    return summary
