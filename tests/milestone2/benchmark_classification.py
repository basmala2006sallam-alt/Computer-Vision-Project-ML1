
import gc
import time

import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, Subset

from src.milestone2.datasets import (
    ClassificationDataset,
    PROJECT_ROOT
)

from src.milestone2.config import ClassificationConfig

from src.milestone2.models import (
    build_efficientnet_b0,
    build_swin_tiny,
    build_convnext_tiny,
    set_frozen_blocks_eval
)

from src.milestone2.train import set_seed


# ============================================================
# 1. Benchmark settings
# ============================================================

MODEL_BUILDERS = {
    "efficientnet_b0": build_efficientnet_b0,
    "swin_tiny": build_swin_tiny,
    "convnext_tiny": build_convnext_tiny
}

BATCH_SIZES = [8, 16, 32, 64]

WARMUP_BATCHES = 3

MEASURED_BATCHES = 10


# ============================================================
# 2. Single training step
# ============================================================

def training_step(
    model,
    images,
    labels,
    criterion,
    optimizer,
    scaler,
    device
):

    images = images.to(
        device,
        non_blocking=True
    )

    labels = labels.to(
        device,
        non_blocking=True
    )

    optimizer.zero_grad(set_to_none=True)

    with torch.autocast(
        device_type="cuda",
        dtype=torch.float16
    ):

        logits = model(images)

        loss = criterion(logits, labels)

    if not torch.isfinite(loss).item():

        raise RuntimeError(
            "Non-finite loss detected"
        )

    scaler.scale(loss).backward()

    scaler.step(optimizer)

    scaler.update()


# ============================================================
# 3. Benchmark one configuration
# ============================================================

def benchmark(model_name, batch_size):

    config = ClassificationConfig(
        model_name=model_name,
        batch_size=batch_size
    )

    set_seed(config.seed)

    device = torch.device("cuda")

    gc.collect()
    torch.cuda.empty_cache()

    # --------------------------------------------------------
    # Build fresh pretrained model
    # --------------------------------------------------------

    model = MODEL_BUILDERS[model_name](
        num_classes=config.num_classes,
        unfreeze_stages=config.unfreeze_stages,
        dropout=config.dropout,
        pretrained=config.pretrained
    ).to(device)

    model.train()

    set_frozen_blocks_eval(model)

    # --------------------------------------------------------
    # Loss, optimizer and AMP
    # --------------------------------------------------------

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        filter(
            lambda p: p.requires_grad,
            model.parameters()
        ),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )

    scaler = torch.amp.GradScaler("cuda")

    # --------------------------------------------------------
    # Select enough TRAIN images for the benchmark
    # --------------------------------------------------------

    dataset = ClassificationDataset("train")

    required_images = batch_size * (
        WARMUP_BATCHES + MEASURED_BATCHES
    )

    generator = torch.Generator().manual_seed(
        config.seed
    )

    indices = torch.randperm(
        len(dataset),
        generator=generator
    )[:required_images].tolist()

    subset = Subset(dataset, indices)

    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True,
        drop_last=True
    )

    iterator = iter(loader)

    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()

    # --------------------------------------------------------
    # Warm-up
    # --------------------------------------------------------

    for _ in range(WARMUP_BATCHES):

        images, labels = next(iterator)

        training_step(
            model,
            images,
            labels,
            criterion,
            optimizer,
            scaler,
            device
        )

    torch.cuda.synchronize()

    # --------------------------------------------------------
    # Measure training speed
    # --------------------------------------------------------

    start_time = time.perf_counter()

    processed_images = 0

    for _ in range(MEASURED_BATCHES):

        images, labels = next(iterator)

        training_step(
            model,
            images,
            labels,
            criterion,
            optimizer,
            scaler,
            device
        )

        processed_images += len(images)

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start_time

    # --------------------------------------------------------
    # Calculate performance metrics
    # --------------------------------------------------------

    throughput = processed_images / elapsed

    peak_allocated = (
        torch.cuda.max_memory_allocated()
        / 1024**2
    )

    peak_reserved = (
        torch.cuda.max_memory_reserved()
        / 1024**2
    )

    total_memory = (
        torch.cuda.get_device_properties(device)
        .total_memory / 1024**2
    )

    estimated_epoch_time = (
        len(dataset) / throughput
    )

    result = {
        "model": model_name,
        "batch_size": batch_size,
        "status": "PASS",
        "measured_images": processed_images,
        "measured_time_s": elapsed,
        "images_per_second": throughput,
        "peak_allocated_mib": peak_allocated,
        "peak_reserved_mib": peak_reserved,
        "allocated_percentage":
            100 * peak_allocated / total_memory,
        "estimated_train_epoch_s":
            estimated_epoch_time
    }

    return result


# ============================================================
# 4. Run all benchmark configurations
# ============================================================

def main():

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is required for this benchmark"
        )

    print("\n========== CLASSIFICATION BENCHMARK ==========")

    print("GPU:", torch.cuda.get_device_name(0))

    print("Batch sizes:", BATCH_SIZES)

    print("Warm-up batches:", WARMUP_BATCHES)

    print("Measured batches:", MEASURED_BATCHES)

    results = []

    output_dir = (
        PROJECT_ROOT
        / "results"
        / "milestone2"
        / "benchmarks"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir
        / "classification_batch_benchmark.csv"
    )

    for model_name in MODEL_BUILDERS:

        for batch_size in BATCH_SIZES:

            print(
                f"\nTesting {model_name} | "
                f"Batch size = {batch_size}"
            )

            try:

                result = benchmark(
                    model_name,
                    batch_size
                )

                print("Status: PASS")

                print(
                    f"Throughput: "
                    f"{result['images_per_second']:.2f} "
                    f"images/s"
                )

                print(
                    f"Peak allocated: "
                    f"{result['peak_allocated_mib']:.2f} MiB"
                )

                print(
                    f"Peak reserved: "
                    f"{result['peak_reserved_mib']:.2f} MiB"
                )

                print(
                    f"Estimated TRAIN epoch: "
                    f"{result['estimated_train_epoch_s']:.2f} s"
                )

            except torch.cuda.OutOfMemoryError:

                print("Status: CUDA OUT OF MEMORY")

                result = {
                    "model": model_name,
                    "batch_size": batch_size,
                    "status": "OOM"
                }

            results.append(result)

            gc.collect()

            torch.cuda.empty_cache()

            # Save after every configuration

            pd.DataFrame(results).to_csv(
                output_path,
                index=False
            )

    print("\n========== BENCHMARK RESULTS ==========")

    print(
        pd.DataFrame(results).to_string(
            index=False
        )
    )

    print("\nResults saved to:")

    print(output_path)

    print("\nBENCHMARK COMPLETED")


if __name__ == "__main__":

    main()
