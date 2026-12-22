import time
import json

import numpy as np
import pandas as pd
import torch

from src.milestone2.datasets import PROJECT_ROOT

from src.milestone2.instance_dataset import (
    InstanceSegmentationDataset
)

from src.milestone2.instance_final_evaluation import (
    load_selected_configuration,
    load_selected_model
)

from src.milestone2.instance_validation import (
    predict_instance
)


# ============================================================
# 1. Benchmark settings
# ============================================================

WARMUP_IMAGES = 10

BENCHMARK_IMAGES = 100

SCORE_THRESHOLD = 0.5

MASK_THRESHOLD = 0.5

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "milestone2"
    / "instance_segmentation"
    / "instance_final"
    / "benchmark"
)


# ============================================================
# 2. Synchronize GPU
# ============================================================

def synchronize(device):

    if device.type == "cuda":

        torch.cuda.synchronize()


# ============================================================
# 3. Materialize retained masks
# ============================================================

def materialize_masks(prediction):

    scores = prediction["scores"]

    labels = prediction["labels"]

    retained = 0

    for index in range(len(scores)):

        if int(labels[index]) != 1:

            continue

        if float(scores[index]) < SCORE_THRESHOLD:

            continue

        mask = prediction["masks"][index, 0]

        binary_mask = (
            mask >= MASK_THRESHOLD
        ).cpu()

        retained += 1

        del mask

        del binary_mask

    return retained


# ============================================================
# 4. Benchmark
# ============================================================

@torch.inference_mode()
def main():

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 60)
    print("MASK R-CNN INFERENCE BENCHMARK")
    print("=" * 60)

    print("Device:", device)

    selected = load_selected_configuration()

    model, config, checkpoint_path = (
        load_selected_model(
            selected,
            device
        )
    )

    model.eval()

    dataset = InstanceSegmentationDataset(
        split="val",
        augment=False,
        image_size=None
    )

    assert len(dataset) >= (
        WARMUP_IMAGES + BENCHMARK_IMAGES
    )

    use_amp = (
        device.type == "cuda"
        and bool(
            config.get(
                "mixed_precision",
                True
            )
        )
    )

    print("Split: VAL")
    print("Batch size: 1")
    print("Mixed precision:", use_amp)
    print("Warmup images:", WARMUP_IMAGES)
    print("Benchmark images:", BENCHMARK_IMAGES)

    # --------------------------------------------------------
    # Warmup
    # --------------------------------------------------------

    for i in range(WARMUP_IMAGES):

        image, _ = dataset[i]

        prediction = predict_instance(
            model=model,
            image=image,
            device=device,
            use_amp=use_amp
        )

        materialize_masks(prediction)

        del prediction

    synchronize(device)

    print("Warmup: PASS")

    if device.type == "cuda":

        torch.cuda.reset_peak_memory_stats()

    # --------------------------------------------------------
    # Timed inference
    # --------------------------------------------------------

    records = []

    for i in range(
        WARMUP_IMAGES,
        WARMUP_IMAGES + BENCHMARK_IMAGES
    ):

        image, _ = dataset[i]

        synchronize(device)

        start = time.perf_counter()

        prediction = predict_instance(
            model=model,
            image=image,
            device=device,
            use_amp=use_amp
        )

        synchronize(device)

        prediction_time = (
            time.perf_counter() - start
        ) * 1000

        synchronize(device)

        mask_start = time.perf_counter()

        retained = materialize_masks(
            prediction
        )

        synchronize(device)

        mask_time = (
            time.perf_counter() - mask_start
        ) * 1000

        total_time = (
            prediction_time + mask_time
        )

        records.append({
            "filename": str(
                dataset.samples.iloc[i][
                    "filename"
                ]
            ),
            "height": image.shape[-2],
            "width": image.shape[-1],
            "prediction_time_ms": prediction_time,
            "mask_materialization_time_ms": mask_time,
            "inference_pipeline_time_ms": total_time,
            "retained_detections": retained
        })

        del prediction

        if len(records) % 20 == 0:

            print(
                f"Benchmarked: "
                f"{len(records)}/"
                f"{BENCHMARK_IMAGES}"
            )

    table = pd.DataFrame(records)

    times = table[
        "inference_pipeline_time_ms"
    ].to_numpy()

    summary = {
        "model": selected["model"],
        "run_name": selected["run_name"],
        "split": "val",
        "batch_size": 1,
        "benchmark_images": BENCHMARK_IMAGES,
        "warmup_images": WARMUP_IMAGES,
        "mixed_precision": use_amp,
        "score_threshold": SCORE_THRESHOLD,
        "mask_threshold": MASK_THRESHOLD,
        "mean_prediction_time_ms": float(
            table["prediction_time_ms"].mean()
        ),
        "mean_mask_materialization_time_ms": float(
            table[
                "mask_materialization_time_ms"
            ].mean()
        ),
        "mean_inference_pipeline_ms": float(
            times.mean()
        ),
        "median_inference_pipeline_ms": float(
            np.median(times)
        ),
        "p95_inference_pipeline_ms": float(
            np.percentile(times, 95)
        ),
        "std_inference_pipeline_ms": float(
            times.std()
        ),
        "sequential_images_per_second": float(
            1000 / times.mean()
        ),
        "total_parameters": int(
            selected["total_parameters"]
        ),
        "checkpoint_size_mib": (
            checkpoint_path.stat().st_size
            / 1024 ** 2
        ),
        "device": str(device)
    }

    if device.type == "cuda":

        summary["gpu_name"] = (
            torch.cuda.get_device_name(device)
        )

        summary["peak_gpu_allocated_mib"] = (
            torch.cuda.max_memory_allocated()
            / 1024 ** 2
        )

        summary["peak_gpu_reserved_mib"] = (
            torch.cuda.max_memory_reserved()
            / 1024 ** 2
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    table.to_csv(
        OUTPUT_DIR
        / "per_image_inference.csv",
        index=False
    )

    pd.DataFrame([summary]).to_csv(
        OUTPUT_DIR
        / "instance_inference_benchmark.csv",
        index=False
    )

    with open(
        OUTPUT_DIR
        / "instance_inference_benchmark.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\n" + "=" * 60)

    print("FINAL INFERENCE BENCHMARK")

    print("=" * 60)

    for key, value in summary.items():

        if isinstance(value, float):

            print(f"{key}: {value:.4f}")

        else:

            print(f"{key}: {value}")

    print("\nResults saved to:", OUTPUT_DIR)

    print("\nBENCHMARK COMPLETED SUCCESSFULLY")


if __name__ == "__main__":

    main()