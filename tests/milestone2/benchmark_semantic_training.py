
import gc
from itertools import islice

import pandas as pd
import torch
import torch.nn as nn

from src.milestone2.datasets import PROJECT_ROOT

from src.milestone2.semantic_dataset import (
    get_semantic_dataloader
)

from src.milestone2.semantic_model import (
    build_semantic_model
)

from src.milestone2.semantic_train import (
    run_semantic_epoch
)

from src.milestone2.train import set_seed


# ============================================================
# 1. Benchmark settings
# ============================================================

BATCH_SIZES = [2, 4, 8, 16, 32, 64]

WARMUP_BATCHES = 3

MEASURED_BATCHES = 10

TRAIN_IMAGES = 2944

SEED = 42

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-4


OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "milestone2"
    / "benchmarks"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_PATH = (
    OUTPUT_DIR
    / "semantic_batch_benchmark.csv"
)


# ============================================================
# 2. GPU cleanup
# ============================================================

def cleanup_gpu():

    gc.collect()

    torch.cuda.empty_cache()


# ============================================================
# 3. Benchmark one batch size
# ============================================================

def benchmark_batch_size(batch_size):

    set_seed(SEED)

    device = torch.device("cuda")

    cleanup_gpu()

    # --------------------------------------------------------
    # Build a fresh model
    # --------------------------------------------------------

    model = build_semantic_model(

        pretrained=True,

        freeze_encoder=False
    )

    model = model.to(device)

    # --------------------------------------------------------
    # Create training DataLoader
    # --------------------------------------------------------

    loader = get_semantic_dataloader(

        split="train",

        batch_size=batch_size,

        num_workers=0,

        seed=SEED
    )

    iterator = iter(loader)

    # --------------------------------------------------------
    # Loss and optimizer
    # --------------------------------------------------------

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(

        model.parameters(),

        lr=LEARNING_RATE,

        weight_decay=WEIGHT_DECAY
    )

    scaler = torch.amp.GradScaler(

        "cuda",

        enabled=True
    )

    torch.cuda.reset_peak_memory_stats()

    # --------------------------------------------------------
    # Warm-up batches
    # --------------------------------------------------------

    print(
        f"Warm-up: {WARMUP_BATCHES} batches",
        flush=True
    )

    run_semantic_epoch(

        model=model,

        loader=islice(
            iterator,
            WARMUP_BATCHES
        ),

        criterion=criterion,

        device=device,

        optimizer=optimizer,

        scaler=scaler,

        use_amp=True
    )

    torch.cuda.synchronize()

    # --------------------------------------------------------
    # Measured training batches
    # --------------------------------------------------------

    print(
        f"Measuring: {MEASURED_BATCHES} batches",
        flush=True
    )

    results = run_semantic_epoch(

        model=model,

        loader=islice(
            iterator,
            MEASURED_BATCHES
        ),

        criterion=criterion,

        device=device,

        optimizer=optimizer,

        scaler=scaler,

        use_amp=True
    )

    torch.cuda.synchronize()

    elapsed = results["epoch_time_s"]

    measured_images = (
        results["total_pixels"] // (256 * 256)
    )

    assert measured_images == (
        MEASURED_BATCHES * batch_size
    )

    # --------------------------------------------------------
    # Calculate speed
    # --------------------------------------------------------

    images_per_second = (
        measured_images / elapsed
    )

    average_batch_time = (
        elapsed / MEASURED_BATCHES
    )

    average_image_time_ms = (
        1000 * elapsed / measured_images
    )

    estimated_train_epoch_s = (
        TRAIN_IMAGES / images_per_second
    )

    # --------------------------------------------------------
    # Measure GPU memory
    # --------------------------------------------------------

    peak_allocated_mib = (

        torch.cuda.max_memory_allocated()

        / 1024**2
    )

    peak_reserved_mib = (

        torch.cuda.max_memory_reserved()

        / 1024**2
    )

    total_gpu_memory_mib = (

        torch.cuda.get_device_properties(0)
        .total_memory

        / 1024**2
    )

    reserved_memory_percentage = (

        100 * peak_reserved_mib

        / total_gpu_memory_mib
    )

    # --------------------------------------------------------
    # Store benchmark results
    # --------------------------------------------------------

    result = {

        "batch_size": batch_size,

        "status": "PASS",

        "warmup_batches": WARMUP_BATCHES,

        "measured_batches": MEASURED_BATCHES,

        "measured_images": measured_images,

        "elapsed_s": elapsed,

        "average_batch_time_s":
            average_batch_time,

        "average_image_time_ms":
            average_image_time_ms,

        "images_per_second":
            images_per_second,

        "estimated_train_epoch_s":
            estimated_train_epoch_s,

        "peak_gpu_allocated_mib":
            peak_allocated_mib,

        "peak_gpu_reserved_mib":
            peak_reserved_mib,

        "total_gpu_memory_mib":
            total_gpu_memory_mib,

        "reserved_memory_percentage":
            reserved_memory_percentage,

        "mixed_precision": True
    }

    print("\nStatus: PASS")

    print(
        f"Throughput: "
        f"{images_per_second:.2f} images/sec"
    )

    print(
        f"Average batch time: "
        f"{average_batch_time:.4f}s"
    )

    print(
        f"Estimated TRAIN epoch: "
        f"{estimated_train_epoch_s:.2f}s"
    )

    print(
        f"Peak allocated: "
        f"{peak_allocated_mib:.2f} MiB"
    )

    print(
        f"Peak reserved: "
        f"{peak_reserved_mib:.2f} MiB"
    )

    print(
        f"Reserved memory: "
        f"{reserved_memory_percentage:.2f}%"
    )

    return result


# ============================================================
# 4. Main benchmark
# ============================================================

def main():

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA GPU is not available."
        )

    print("\n========================================")
    print("SEMANTIC SEGMENTATION GPU BENCHMARK")
    print("========================================")

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

    total_memory = (

        torch.cuda.get_device_properties(0)
        .total_memory

        / 1024**2
    )

    print(
        f"Total GPU memory: {total_memory:.2f} MiB"
    )

    print("Model: U-Net ResNet34")

    print("Mixed precision: FP16")

    print("Encoder frozen: False")

    print("Batch sizes:", BATCH_SIZES)

    all_results = []

    # --------------------------------------------------------
    # Evaluate each batch size
    # --------------------------------------------------------

    for batch_size in BATCH_SIZES:

        print("\n----------------------------------------")

        print(f"BATCH SIZE: {batch_size}")

        print("----------------------------------------")

        try:

            result = benchmark_batch_size(
                batch_size
            )

        except torch.cuda.OutOfMemoryError:

            print("\nStatus: CUDA OUT OF MEMORY")

            result = {

                "batch_size": batch_size,

                "status": "OOM",

                "mixed_precision": True
            }

        finally:

            cleanup_gpu()

        all_results.append(result)

        # Save results after every benchmark.

        pd.DataFrame(all_results).to_csv(

            OUTPUT_PATH,

            index=False
        )

    # --------------------------------------------------------
    # Final comparison
    # --------------------------------------------------------

    dataframe = pd.DataFrame(all_results)

    print("\n========================================")

    print("FINAL BENCHMARK RESULTS")

    print("========================================")

    display_columns = [

        "batch_size",

        "status",

        "images_per_second",

        "estimated_train_epoch_s",

        "peak_gpu_allocated_mib",

        "peak_gpu_reserved_mib",

        "reserved_memory_percentage"
    ]

    available_columns = [

        column

        for column in display_columns

        if column in dataframe.columns
    ]

    print(

        dataframe[available_columns].to_string(

            index=False,

            float_format=lambda x: f"{x:.2f}"
        )
    )

    successful = dataframe.loc[

        dataframe["status"] == "PASS"
    ]

    if len(successful) > 0:

        fastest = successful.loc[

            successful["images_per_second"].idxmax()
        ]

        print("\n========== FASTEST CONFIGURATION ==========")

        print(

            "Fastest batch size:",

            int(fastest["batch_size"])
        )

        print(

            f"Throughput: "
            f"{fastest['images_per_second']:.2f} "
            f"images/sec"
        )

        print(

            f"Estimated TRAIN epoch: "
            f"{fastest['estimated_train_epoch_s']:.2f}s"
        )

        print(

            f"Peak reserved memory: "
            f"{fastest['peak_gpu_reserved_mib']:.2f} MiB"
        )

    else:

        print(
            "No successful batch size found."
        )

    print("\nResults saved to:")

    print(OUTPUT_PATH)

    print("\n========================================")

    print("SEMANTIC GPU BENCHMARK COMPLETED")

    print("========================================")


if __name__ == "__main__":

    main()
