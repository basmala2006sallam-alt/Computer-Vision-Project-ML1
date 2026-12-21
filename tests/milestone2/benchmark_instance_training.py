
import gc
import time

import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader, Subset

from src.milestone2.datasets import PROJECT_ROOT

from src.milestone2.instance_dataset import (
    InstanceSegmentationDataset,
    instance_collate_fn
)

from src.milestone2.instance_model import (
    build_instance_model,
    RESOLUTION_CONFIGS
)

from src.milestone2.instance_train import (
    train_instance_epoch
)

from src.milestone2.instance_validation import (
    evaluate_instance
)

from src.milestone2.train import set_seed


# ============================================================
# 1. Benchmark settings
# ============================================================

SEED = 42

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-4

EFFECTIVE_BATCH_SIZE = 8

BATCH_SIZES = [1, 2, 4, 8]

BACKBONE_STAGES = [3, 5]

WARMUP_IMAGES = 8

MEASURED_IMAGES = 16

STRESS_IMAGES = 8

VAL_BENCHMARK_IMAGES = 12

MEMORY_LIMIT_PERCENT = 85.0

USE_AMP = True


RESULTS_ROOT = (
    PROJECT_ROOT
    / "results"
    / "milestone2"
    / "instance_segmentation"
)

STATISTICS_PATH = (
    RESULTS_ROOT
    / "original_resolution_verification"
    / "original_resolution_statistics.csv"
)

OUTPUT_DIR = (
    RESULTS_ROOT
    / "gpu_benchmark"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. GPU utilities
# ============================================================

def cleanup_gpu():

    gc.collect()

    torch.cuda.empty_cache()

    torch.cuda.synchronize()


def get_gpu_memory():

    total_mib = (

        torch.cuda.get_device_properties(0)
        .total_memory / 1024**2
    )

    allocated_mib = (

        torch.cuda.max_memory_allocated()
        / 1024**2
    )

    reserved_mib = (

        torch.cuda.max_memory_reserved()
        / 1024**2
    )

    return {

        "gpu_total_mib": total_mib,

        "peak_allocated_mib": allocated_mib,

        "peak_reserved_mib": reserved_mib,

        "reserved_memory_percent":
            100 * reserved_mib / total_mib
    }


def is_out_of_memory(error):

    return (

        isinstance(error, torch.cuda.OutOfMemoryError)

        or "out of memory" in str(error).lower()
    )


# ============================================================
# 3. Load original image dimensions
# ============================================================

def load_statistics():

    statistics = pd.read_csv(
        STATISTICS_PATH
    )

    train = statistics.loc[

        statistics["split"] == "TRAIN"

    ].copy()

    val = statistics.loc[

        statistics["split"] == "VAL"

    ].copy()

    assert len(train) == 2944

    assert len(val) == 736

    assert train["image_id"].is_unique

    assert val["image_id"].is_unique

    return train, val


# ============================================================
# 4. Estimate model input dimensions
# ============================================================

def estimate_resized_dimensions(
    records,
    min_size,
    max_size
):

    records = records.copy()

    heights = records["height"].to_numpy()

    widths = records["width"].to_numpy()

    scales = np.minimum(

        min_size / np.minimum(heights, widths),

        max_size / np.maximum(heights, widths)
    )

    resized_h = np.maximum(

        1,

        np.floor(heights * scales).astype(int)
    )

    resized_w = np.maximum(

        1,

        np.floor(widths * scales).astype(int)
    )

    records["resized_height"] = resized_h

    records["resized_width"] = resized_w

    # Mask R-CNN pads input tensors to multiples of 32.

    records["padded_height"] = (

        np.ceil(resized_h / 32) * 32

    ).astype(int)

    records["padded_width"] = (

        np.ceil(resized_w / 32) * 32

    ).astype(int)

    records["padded_pixels"] = (

        records["padded_height"]

        * records["padded_width"]
    )

    records["original_pixels"] = heights * widths

    return records


# ============================================================
# 5. Select representative and stress-test images
# ============================================================

def select_training_indices():

    rng = np.random.default_rng(SEED)

    indices = rng.choice(

        2944,

        size=WARMUP_IMAGES + MEASURED_IMAGES,

        replace=False
    )

    warmup = indices[:WARMUP_IMAGES].tolist()

    measured = indices[WARMUP_IMAGES:].tolist()

    return warmup, measured


def select_stress_indices(records):

    # Tall images increase the padded batch height.

    tall = records.loc[

        records["resized_height"]

        >= records["resized_width"]

    ].sort_values(

        ["padded_pixels", "padded_height"],

        ascending=False
    )

    # Wide images increase the padded batch width.

    wide = records.loc[

        records["resized_width"]

        > records["resized_height"]

    ].sort_values(

        ["padded_pixels", "padded_width"],

        ascending=False
    )

    tall_ids = tall["image_id"].head(4).tolist()

    wide_ids = wide["image_id"].head(4).tolist()

    indices = []

    # Interleave tall and wide images to stress padding.

    for a, b in zip(tall_ids, wide_ids):

        indices.extend([
            int(a),
            int(b)
        ])

    # Fill any missing entries.

    for index in records.sort_values(

        "padded_pixels",

        ascending=False

    )["image_id"]:

        if len(indices) >= STRESS_IMAGES:

            break

        if int(index) not in indices:

            indices.append(int(index))

    assert len(indices) == STRESS_IMAGES

    assert len(set(indices)) == STRESS_IMAGES

    return indices


def select_validation_indices(records):

    rng = np.random.default_rng(SEED)

    # Include images requiring large output masks.

    original_largest = records.nlargest(

        4,

        "original_pixels"

    )["image_id"].tolist()

    # Include images requiring large internal tensors.

    internal_largest = records.nlargest(

        4,

        "padded_pixels"

    )["image_id"].tolist()

    indices = list(dict.fromkeys(

        original_largest + internal_largest
    ))

    # Complete the subset using random validation images.

    remaining = [

        int(index)

        for index in records["image_id"]

        if int(index) not in indices
    ]

    extra = rng.choice(

        remaining,

        size=VAL_BENCHMARK_IMAGES - len(indices),

        replace=False
    ).tolist()

    indices.extend(extra)

    assert len(indices) == VAL_BENCHMARK_IMAGES

    assert len(set(indices)) == VAL_BENCHMARK_IMAGES

    return [int(index) for index in indices]


# ============================================================
# 6. Create benchmark DataLoader
# ============================================================

def create_loader(
    dataset,
    indices,
    batch_size
):

    return DataLoader(

        Subset(dataset, indices),

        batch_size=batch_size,

        shuffle=False,

        num_workers=0,

        pin_memory=True,

        drop_last=False,

        collate_fn=instance_collate_fn
    )


# ============================================================
# 7. Benchmark one training configuration
# ============================================================

def benchmark_training(
    dataset,
    resolution_name,
    min_size,
    max_size,
    stages,
    batch_size,
    warmup_indices,
    measured_indices,
    stress_indices
):

    set_seed(SEED)

    cleanup_gpu()

    device = torch.device("cuda")

    accumulation_steps = (

        EFFECTIVE_BATCH_SIZE // batch_size
    )

    record = {

        "resolution": resolution_name,

        "min_size": min_size,

        "max_size": max_size,

        "trainable_backbone_layers": stages,

        "micro_batch_size": batch_size,

        "accumulation_steps": accumulation_steps,

        "effective_batch_size":
            batch_size * accumulation_steps,

        "mixed_precision": USE_AMP,

        "status": "STARTED"
    }

    model = None

    optimizer = None

    scaler = None

    phase = "model_initialization"

    try:

        model = build_instance_model(

            pretrained=True,

            trainable_backbone_layers=stages,

            min_size=min_size,

            max_size=max_size

        ).to(device)

        optimizer = torch.optim.AdamW(

            [

                p

                for p in model.parameters()

                if p.requires_grad
            ],

            lr=LEARNING_RATE,

            weight_decay=WEIGHT_DECAY
        )

        scaler = torch.amp.GradScaler(

            "cuda",

            enabled=USE_AMP,

            init_scale=1024.0
        )

        # ----------------------------------------------------
        # A. Warmup
        # ----------------------------------------------------

        phase = "warmup"

        warmup_loader = create_loader(

            dataset,

            warmup_indices,

            batch_size
        )

        torch.cuda.reset_peak_memory_stats()

        warmup = train_instance_epoch(

            model=model,

            loader=warmup_loader,

            optimizer=optimizer,

            scaler=scaler,

            device=device,

            accumulation_steps=accumulation_steps,

            use_amp=USE_AMP,

            verbose=False
        )

        warmup_memory = get_gpu_memory()

        # ----------------------------------------------------
        # B. Representative training benchmark
        # ----------------------------------------------------

        phase = "representative_training"

        measured_loader = create_loader(

            dataset,

            measured_indices,

            batch_size
        )

        torch.cuda.reset_peak_memory_stats()

        measured = train_instance_epoch(

            model=model,

            loader=measured_loader,

            optimizer=optimizer,

            scaler=scaler,

            device=device,

            accumulation_steps=accumulation_steps,

            use_amp=USE_AMP,

            verbose=False
        )

        measured_memory = get_gpu_memory()

        # ----------------------------------------------------
        # C. Stress test using large padded inputs
        # ----------------------------------------------------

        phase = "stress_training"

        stress_loader = create_loader(

            dataset,

            stress_indices,

            batch_size
        )

        torch.cuda.reset_peak_memory_stats()

        stress = train_instance_epoch(

            model=model,

            loader=stress_loader,

            optimizer=optimizer,

            scaler=scaler,

            device=device,

            accumulation_steps=accumulation_steps,

            use_amp=USE_AMP,

            verbose=False
        )

        stress_memory = get_gpu_memory()

        # ----------------------------------------------------
        # D. Store measured results
        # ----------------------------------------------------

        peak_reserved = max(

            warmup_memory["peak_reserved_mib"],

            measured_memory["peak_reserved_mib"],

            stress_memory["peak_reserved_mib"]
        )

        peak_allocated = max(

            warmup_memory["peak_allocated_mib"],

            measured_memory["peak_allocated_mib"],

            stress_memory["peak_allocated_mib"]
        )

        memory_percent = (

            100 * peak_reserved

            / measured_memory["gpu_total_mib"]
        )

        skipped_updates = sum(

            result["skipped_optimizer_updates"]

            for result in [warmup, measured, stress]
        )

        throughput = measured[
            "train_images_per_second"
        ]

        estimated_epoch_time = (

            len(dataset) / throughput
        )

        record.update({

            "gpu_total_mib":
                measured_memory["gpu_total_mib"],

            "peak_allocated_mib":
                peak_allocated,

            "peak_reserved_mib":
                peak_reserved,

            "reserved_memory_percent":
                memory_percent,

            "training_images_per_second":
                throughput,

            "stress_images_per_second":
                stress["train_images_per_second"],

            "estimated_train_epoch_s":
                estimated_epoch_time,

            "measured_train_loss":
                measured["train_loss"],

            "stress_train_loss":
                stress["train_loss"],

            "successful_optimizer_updates":
                sum(
                    result["optimizer_updates"]
                    for result in [
                        warmup, measured, stress
                    ]
                ),

            "skipped_optimizer_updates":
                skipped_updates
        })

        if skipped_updates > 0:

            record["status"] = "AMP_SKIPPED_UPDATES"

        elif memory_percent >= MEMORY_LIMIT_PERCENT:

            record["status"] = "PASS_HIGH_MEMORY"

        else:

            record["status"] = "PASS"

    except RuntimeError as error:

        if not is_out_of_memory(error):

            raise

        record.update({

            "status": "OOM",

            "failed_phase": phase,

            "error": str(error),

            **get_gpu_memory()
        })

    finally:

        del model
        del optimizer
        del scaler

        cleanup_gpu()

    return record


# ============================================================
# 8. Benchmark validation memory separately
# ============================================================

def benchmark_validation(
    dataset,
    indices,
    resolution_name,
    min_size,
    max_size,
    stages
):

    set_seed(SEED)

    cleanup_gpu()

    device = torch.device("cuda")

    record = {

        "resolution": resolution_name,

        "min_size": min_size,

        "max_size": max_size,

        "trainable_backbone_layers": stages,

        "validation_images": len(indices),

        "status": "STARTED"
    }

    model = None

    try:

        model = build_instance_model(

            pretrained=True,

            trainable_backbone_layers=stages,

            min_size=min_size,

            max_size=max_size

        ).to(device)

        model.eval()

        # Warmup with two validation images.

        warmup_loader = create_loader(

            dataset,

            indices[:2],

            batch_size=1
        )

        torch.cuda.reset_peak_memory_stats()

        evaluate_instance(

            model=model,

            loader=warmup_loader,

            device=device,

            use_amp=USE_AMP,

            verbose=False
        )

        warmup_memory = get_gpu_memory()

        # Actual validation benchmark.

        loader = create_loader(

            dataset,

            indices,

            batch_size=1
        )

        torch.cuda.reset_peak_memory_stats()

        results = evaluate_instance(

            model=model,

            loader=loader,

            device=device,

            use_amp=USE_AMP,

            verbose=False
        )

        memory = get_gpu_memory()

        peak_reserved = max(

            memory["peak_reserved_mib"],

            warmup_memory["peak_reserved_mib"]
        )

        peak_allocated = max(

            memory["peak_allocated_mib"],

            warmup_memory["peak_allocated_mib"]
        )

        memory_percent = (

            100 * peak_reserved

            / memory["gpu_total_mib"]
        )

        validation_time = results["val_time_s"]

        time_per_image = (

            validation_time / len(indices)
        )

        record.update({

            **memory,

            "peak_allocated_mib":
                peak_allocated,

            "peak_reserved_mib":
                peak_reserved,

            "reserved_memory_percent":
                memory_percent,

            "validation_time_s":
                validation_time,

            "validation_ms_per_image":
                1000 * time_per_image,

            "estimated_full_val_time_s":
                time_per_image * len(dataset),

            "number_of_predictions":
                results["number_of_predictions"],

            "predictions_per_image":

                results["number_of_predictions"]

                / len(indices),

            "status": (

                "PASS_HIGH_MEMORY"

                if memory_percent >= MEMORY_LIMIT_PERCENT

                else "PASS"
            )
        })

    except RuntimeError as error:

        if not is_out_of_memory(error):

            raise

        record.update({

            "status": "OOM",

            "error": str(error),

            **get_gpu_memory()
        })

    finally:

        del model

        cleanup_gpu()

    return record


# ============================================================
# 9. Save benchmark results after every configuration
# ============================================================

def save_results(train_records, val_records):

    pd.DataFrame(train_records).to_csv(

        OUTPUT_DIR / "instance_training_benchmark.csv",

        index=False
    )

    pd.DataFrame(val_records).to_csv(

        OUTPUT_DIR / "instance_validation_benchmark.csv",

        index=False
    )


# ============================================================
# 10. Choose candidate batch settings
#
# This is feasibility selection only.
# Model quality is NOT evaluated here.
# ============================================================

def recommend_configurations(
    train_records,
    val_records
):

    training = pd.DataFrame(train_records)

    validation = pd.DataFrame(val_records)

    recommendations = []

    for resolution, sizes in RESOLUTION_CONFIGS.items():

        for stages in BACKBONE_STAGES:

            subset = training.loc[

                (training["resolution"] == resolution)

                & (

                    training["trainable_backbone_layers"]

                    == stages
                )

                & (training["status"] == "PASS")
            ].copy()

            val_subset = validation.loc[

                (validation["resolution"] == resolution)

                & (

                    validation["trainable_backbone_layers"]

                    == stages
                )
            ]

            val_status = (

                val_subset.iloc[0]["status"]

                if len(val_subset) > 0

                else "NOT_TESTED"
            )

            if len(subset) == 0 or val_status != "PASS":

                recommendations.append({

                    "resolution": resolution,

                    "min_size": sizes[0],

                    "max_size": sizes[1],

                    "trainable_backbone_layers": stages,

                    "validation_status": val_status,

                    "recommendation":
                        "NEEDS_FURTHER_MEMORY_TESTING"
                })

                continue

            # Prefer the fastest safe batch configuration.

            subset = subset.sort_values(

                [

                    "training_images_per_second",

                    "peak_reserved_mib"
                ],

                ascending=[False, True]
            )

            best = subset.iloc[0].to_dict()

            val_time = float(

                val_subset.iloc[0]
                ["estimated_full_val_time_s"]
            )

            best["validation_status"] = val_status

            best["estimated_full_val_time_s"] = val_time

            best["estimated_total_epoch_s"] = (

                best["estimated_train_epoch_s"]

                + val_time
            )

            best["estimated_20_epoch_minutes"] = (

                best["estimated_total_epoch_s"]

                * 20 / 60
            )

            best["recommendation"] = (

                "CANDIDATE_FOR_OFFICIAL_TRAINING"
            )

            recommendations.append(best)

    recommendations = pd.DataFrame(

        recommendations
    )

    recommendations.to_csv(

        OUTPUT_DIR / "instance_recommended_configs.csv",

        index=False
    )

    return recommendations


# ============================================================
# 11. Main benchmark
# ============================================================

def main():

    if not torch.cuda.is_available():

        raise RuntimeError("CUDA GPU unavailable.")

    torch.set_num_threads(4)

    set_seed(SEED)

    start = time.perf_counter()

    print("\n========================================")

    print("COMPREHENSIVE INSTANCE GPU BENCHMARK")

    print("========================================")

    print("GPU:", torch.cuda.get_device_name(0))

    print(

        "GPU memory (MiB):",

        torch.cuda.get_device_properties(0)
        .total_memory / 1024**2
    )

    print("Mixed precision:", USE_AMP)

    print("Effective batch size:", EFFECTIVE_BATCH_SIZE)

    print("Candidate batch sizes:", BATCH_SIZES)

    train_stats, val_stats = load_statistics()

    train_dataset = InstanceSegmentationDataset(

        "train",

        augment=True,

        image_size=None
    )

    val_dataset = InstanceSegmentationDataset(

        "val",

        augment=False,

        image_size=None
    )

    # Verify that recorded IDs match current dataset order.

    assert (

        train_stats.sort_values("image_id")
        ["filename"].tolist()

        == train_dataset.samples["filename"].tolist()
    )

    assert (

        val_stats.sort_values("image_id")
        ["filename"].tolist()

        == val_dataset.samples["filename"].tolist()
    )

    warmup_indices, measured_indices = (

        select_training_indices()
    )

    train_records = []

    val_records = []

    # --------------------------------------------------------
    # Benchmark every resolution and fine-tuning configuration.
    # --------------------------------------------------------

    for resolution_name, sizes in RESOLUTION_CONFIGS.items():

        min_size, max_size = sizes

        resized_train = estimate_resized_dimensions(

            train_stats,

            min_size,

            max_size
        )

        resized_val = estimate_resized_dimensions(

            val_stats,

            min_size,

            max_size
        )

        stress_indices = select_stress_indices(

            resized_train
        )

        val_indices = select_validation_indices(

            resized_val
        )

        for stages in BACKBONE_STAGES:

            print("\n========================================")

            print("Resolution:", resolution_name)

            print("Min / Max:", min_size, max_size)

            print("Trainable backbone stages:", stages)

            print("========================================")

            # ------------------------------------------------
            # Training benchmark
            # ------------------------------------------------

            stop_larger_batches = False

            for batch_size in BATCH_SIZES:

                if stop_larger_batches:

                    train_records.append({

                        "resolution": resolution_name,

                        "min_size": min_size,

                        "max_size": max_size,

                        "trainable_backbone_layers": stages,

                        "micro_batch_size": batch_size,

                        "status":
                            "SKIPPED_MEMORY_SAFETY"
                    })

                    save_results(

                        train_records,

                        val_records
                    )

                    continue

                print(

                    f"\nTesting batch size {batch_size}...",

                    flush=True
                )

                result = benchmark_training(

                    dataset=train_dataset,

                    resolution_name=resolution_name,

                    min_size=min_size,

                    max_size=max_size,

                    stages=stages,

                    batch_size=batch_size,

                    warmup_indices=warmup_indices,

                    measured_indices=measured_indices,

                    stress_indices=stress_indices
                )

                train_records.append(result)

                print("Status:", result["status"])

                if "training_images_per_second" in result:

                    print(

                        f"Training throughput: "

                        f"{result['training_images_per_second']:.2f}"

                        " images/s"
                    )

                    print(

                        f"Peak reserved GPU memory: "

                        f"{result['peak_reserved_mib']:.2f} MiB"
                    )

                    print(

                        f"Reserved memory: "

                        f"{result['reserved_memory_percent']:.2f}%"
                    )

                    print(

                        f"Estimated TRAIN epoch: "

                        f"{result['estimated_train_epoch_s']:.2f}s"
                    )

                    print(

                        "Skipped AMP updates:",

                        result["skipped_optimizer_updates"]
                    )

                if result["status"] in [

                    "OOM",

                    "PASS_HIGH_MEMORY"
                ]:

                    stop_larger_batches = True

                    print(

                        "Skipping larger batches "

                        "for this configuration."
                    )

                save_results(

                    train_records,

                    val_records
                )

            # ------------------------------------------------
            # Validation benchmark
            # ------------------------------------------------

            print(

                "\nTesting validation memory...",

                flush=True
            )

            val_result = benchmark_validation(

                dataset=val_dataset,

                indices=val_indices,

                resolution_name=resolution_name,

                min_size=min_size,

                max_size=max_size,

                stages=stages
            )

            val_records.append(val_result)

            print(

                "Validation status:",

                val_result["status"]
            )

            if "validation_ms_per_image" in val_result:

                print(

                    f"Validation pipeline time: "

                    f"{val_result['validation_ms_per_image']:.2f}"

                    " ms/image"
                )

                print(

                    f"Validation peak reserved: "

                    f"{val_result['peak_reserved_mib']:.2f}"

                    " MiB"
                )

            save_results(

                train_records,

                val_records
            )

    # --------------------------------------------------------
    # Final recommendation table
    # --------------------------------------------------------

    recommendations = recommend_configurations(

        train_records,

        val_records
    )

    print("\n========================================")

    print("FINAL GPU BENCHMARK RECOMMENDATIONS")

    print("========================================")

    columns = [

        "resolution",

        "min_size",

        "max_size",

        "trainable_backbone_layers",

        "micro_batch_size",

        "accumulation_steps",

        "training_images_per_second",

        "peak_reserved_mib",

        "estimated_total_epoch_s",

        "estimated_20_epoch_minutes",

        "recommendation"
    ]

    available = [

        column

        for column in columns

        if column in recommendations.columns
    ]

    print(

        recommendations[available].to_string(

            index=False,

            float_format=lambda value: f"{value:.2f}"
        )
    )

    candidates = recommendations.loc[

        recommendations["recommendation"]

        == "CANDIDATE_FOR_OFFICIAL_TRAINING"
    ]

    elapsed = time.perf_counter() - start

    print("\nCandidate configurations:", len(candidates))

    print("Total configurations:", len(recommendations))

    print(f"Benchmark time: {elapsed:.2f}s")

    print("Official training performed: NO")

    print("TEST evaluated: NO")

    print("\nOutput directory:", OUTPUT_DIR)

    print("\nALL INSTANCE GPU BENCHMARKS COMPLETED")


if __name__ == "__main__":

    main()
