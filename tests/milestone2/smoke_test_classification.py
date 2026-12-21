
import argparse
import math
import time

import torch
import torch.nn as nn

from torch.utils.data import DataLoader, Subset

from src.milestone2.config import ClassificationConfig
from src.milestone2.datasets import ClassificationDataset

from src.milestone2.models import (
    build_efficientnet_b0,
    build_swin_tiny,
    build_convnext_tiny,
    count_parameters
)

from src.milestone2.train import (
    set_seed,
    run_epoch
)


def main():

    # ========================================================
    # 1. Select classification model
    # ========================================================

    parser = argparse.ArgumentParser(
        description="Milestone 2 Classification Smoke Test"
    )

    parser.add_argument(
        "--model",
        choices=[
            "efficientnet_b0",
            "swin_tiny",
            "convnext_tiny"
        ],
        default="efficientnet_b0"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8
    )

    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("Batch size must be positive")

    config = ClassificationConfig(
        model_name=args.model,
        batch_size=args.batch_size
    )

    builders = {
        "efficientnet_b0": build_efficientnet_b0,
        "swin_tiny": build_swin_tiny,
        "convnext_tiny": build_convnext_tiny
    }

    # ========================================================
    # 2. Reproducibility and hardware configuration
    # ========================================================

    set_seed(config.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    use_amp = (
        config.mixed_precision
        and device.type == "cuda"
    )

    print("\n========== SMOKE TEST ==========")

    print("Model:", config.model_name)
    print("Device:", device)
    print("Mixed precision:", use_amp)
    print("Batch size:", config.batch_size)
    print("Learning rate:", config.learning_rate)
    print("Unfreeze stages:", config.unfreeze_stages)
    print("Seed:", config.seed)

    # ========================================================
    # 3. Build selected model
    # ========================================================

    model = builders[config.model_name](
        num_classes=config.num_classes,
        unfreeze_stages=config.unfreeze_stages,
        dropout=config.dropout,
        pretrained=config.pretrained
    ).to(device)

    parameters = count_parameters(model)

    print("\n========== MODEL PARAMETERS ==========")

    print("Total parameters:", parameters["total"])
    print("Trainable parameters:", parameters["trainable"])
    print("Frozen parameters:", parameters["frozen"])

    print(
        f"Trainable percentage: "
        f"{parameters['trainable_percentage']:.2f}%"
    )

    # ========================================================
    # 4. Select small TRAIN and VAL subsets
    # ========================================================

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

    train_subset = Subset(
        train_dataset,
        train_indices
    )

    val_subset = Subset(
        val_dataset,
        val_indices
    )

    train_loader = DataLoader(
        train_subset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=(device.type == "cuda"),
        generator=generator
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=(device.type == "cuda")
    )

    print("\n========== DATASET ==========")

    print("TRAIN images:", len(train_subset))
    print("VAL images:", len(val_subset))
    print("TRAIN batches:", len(train_loader))
    print("VAL batches:", len(val_loader))

    # ========================================================
    # 5. Loss, optimizer and mixed precision
    # ========================================================

    criterion = nn.CrossEntropyLoss(
        label_smoothing=config.label_smoothing
    )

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

    # ========================================================
    # 6. Save parameters before training
    # ========================================================

    before = {
        name: param.detach().cpu().clone()
        for name, param in model.named_parameters()
    }

    frozen_buffers_before = {}

    for i, block in enumerate(model.features):

        if not any(
            p.requires_grad for p in block.parameters()
        ):

            for name, buffer in block.named_buffers():

                frozen_buffers_before[(i, name)] = (
                    buffer.detach().cpu().clone()
                )

    if device.type == "cuda":

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    # ========================================================
    # 7. Run one small training epoch
    # ========================================================

    print("\nRunning TRAIN ...")

    train_start = time.perf_counter()

    train_metrics = run_epoch(
        model=model,
        loader=train_loader,
        criterion=criterion,
        device=device,
        optimizer=optimizer,
        scaler=scaler,
        use_amp=use_amp
    )

    if device.type == "cuda":
        torch.cuda.synchronize()

    train_time = time.perf_counter() - train_start

    print("TRAIN loss:", train_metrics["loss"])
    print("TRAIN accuracy:", train_metrics["accuracy"])
    print(f"TRAIN time: {train_time:.3f} s")

    print(
        f"TRAIN throughput: "
        f"{len(train_subset) / train_time:.2f} images/s"
    )

    assert math.isfinite(
        train_metrics["loss"]
    ), "Non-finite TRAIN loss"

    # ========================================================
    # 8. Verify parameter updates
    # ========================================================

    frozen_changed = 0
    trainable_changed = 0

    for name, param in model.named_parameters():

        changed = not torch.equal(
            before[name],
            param.detach().cpu()
        )

        if param.requires_grad and changed:

            trainable_changed += 1

        elif not param.requires_grad and changed:

            frozen_changed += 1

    print("\n========== PARAMETER CHECK ==========")

    print(
        "Trainable tensors changed:",
        trainable_changed
    )

    print(
        "Frozen tensors changed:",
        frozen_changed
    )

    assert trainable_changed > 0, (
        "No trainable parameters were updated"
    )

    assert frozen_changed == 0, (
        "Frozen parameters were modified"
    )

    # ========================================================
    # 9. Verify frozen buffers
    # ========================================================

    frozen_buffers_changed = 0

    for (i, name), old_buffer in frozen_buffers_before.items():

        new_buffer = dict(
            model.features[i].named_buffers()
        )[name]

        if not torch.equal(
            old_buffer,
            new_buffer.detach().cpu()
        ):

            frozen_buffers_changed += 1

    print(
        "Frozen buffers changed:",
        frozen_buffers_changed
    )

    assert frozen_buffers_changed == 0, (
        "Frozen buffers were modified"
    )

    # ========================================================
    # 10. Run validation
    # ========================================================

    before_val = {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }

    print("\nRunning VAL ...")

    val_start = time.perf_counter()

    val_metrics = run_epoch(
        model=model,
        loader=val_loader,
        criterion=criterion,
        device=device,
        use_amp=use_amp
    )

    if device.type == "cuda":
        torch.cuda.synchronize()

    val_time = time.perf_counter() - val_start

    print("VAL loss:", val_metrics["loss"])
    print("VAL accuracy:", val_metrics["accuracy"])
    print(f"VAL time: {val_time:.3f} s")

    assert math.isfinite(
        val_metrics["loss"]
    ), "Non-finite VAL loss"

    val_changes = sum(

        not torch.equal(
            before_val[name],
            value.detach().cpu()
        )

        for name, value in model.state_dict().items()

    )

    print(
        "Model tensors changed during VAL:",
        val_changes
    )

    assert val_changes == 0, (
        "Model was modified during validation"
    )

    # ========================================================
    # 11. GPU memory measurement
    # ========================================================

    if device.type == "cuda":

        torch.cuda.synchronize()

        allocated = (
            torch.cuda.max_memory_allocated(device)
            / 1024**2
        )

        reserved = (
            torch.cuda.max_memory_reserved(device)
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
            f"Peak allocated percentage: "
            f"{100 * allocated / total:.2f}%"
        )

    # ========================================================
    # 12. Final result
    # ========================================================

    print("\n================================")
    print("Model:", config.model_name)
    print("ALL SMOKE TEST CHECKS PASSED")
    print("================================")


if __name__ == "__main__":

    main()
