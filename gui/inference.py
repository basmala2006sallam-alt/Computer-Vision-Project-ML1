"""Lazy, strict inference wrappers reusing the original repository src/ modules.

Constraints honored:
- Zero retraining or refitting of scalers / BoVW vocabularies / mRMR selectors.
- Missing checkpoints or PyTorch dependencies raise clear, typed errors before heavy imports.
- Never substitutes random or generic ImageNet weights for trained pet checkpoints.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from gui.config import (
    BOVW_VOCAB_PATH,
    CLASSICAL_FEATURE_SETS,
    DEEP_CLASSIFIERS,
    DEFAULT_DEVICE_ENV,
    DeepClassifierSpec,
    IMAGENET_MEAN,
    IMAGENET_STD,
    INSTANCE_BEST_CONFIG_CSV,
    INSTANCE_CHECKPOINT_OVERRIDE,
    INSTANCE_COLORS_RGB,
    INSTANCE_DEFAULT_CHECKPOINT,
    M2_INS_CHECKPOINTS_DIR,
    M2_SEM_CHECKPOINTS_DIR,
    M2_SEM_RESULTS_DIR,
    MRMR_RESULTS_DIR,
    REPO_ROOT,
    SEGMENTATION_IMAGE_SIZE,
    SEMANTIC_CLASSES,
    SEMANTIC_MODEL_RUN,
    relative_path_str,
)
from gui.utils import load_class_mapping


# =============================================================================
# Runtime environment & artifact checks (never trigger heavy imports needlessly)
# =============================================================================

def is_torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def is_smp_available() -> bool:
    try:
        import segmentation_models_pytorch  # noqa: F401
        return True
    except Exception:
        return False


def get_device_info(preference: str | None = None) -> dict[str, Any]:
    """Automatically select CUDA GPU when available, otherwise CPU."""
    env_pref = os.environ.get(DEFAULT_DEVICE_ENV, "auto").strip().lower()
    mode = (preference or env_pref or "auto").lower()

    if not is_torch_available():
        return {
            "torch_available": False,
            "device": "cpu",
            "label": "CPU (PyTorch unavailable)",
            "cuda_available": False,
        }

    import torch

    cuda_ok = bool(torch.cuda.is_available())
    if mode == "cpu":
        return {"torch_available": True, "device": "cpu", "label": "CPU", "cuda_available": cuda_ok}
    if cuda_ok:
        try:
            gpu = torch.cuda.get_device_name(0)
        except Exception:
            gpu = "CUDA GPU"
        return {"torch_available": True, "device": "cuda", "label": f"GPU · {gpu}", "cuda_available": True}
    return {"torch_available": True, "device": "cpu", "label": "CPU", "cuda_available": False}


def check_vit_weights_cached() -> tuple[bool, str]:
    if not is_torch_available():
        return False, "PyTorch is not installed in this environment."
    try:
        import torch

        hub_dir = Path(torch.hub.get_dir()) / "checkpoints"
        if hub_dir.is_dir():
            matches = list(hub_dir.glob("vit_b_16-*.pth"))
            if matches:
                return True, matches[0].name
        return False, "ViT-B/16 IMAGENET1K_V1 weights (~330 MiB) are not cached locally."
    except Exception:
        return False, "Unable to inspect local Torch Hub cache."


def resolve_semantic_checkpoint() -> tuple[Path, str]:
    selection_csv = M2_SEM_RESULTS_DIR / "trial_comparison" / "best_semantic_configuration.csv"
    run_name = SEMANTIC_MODEL_RUN
    if selection_csv.is_file():
        try:
            df = pd.read_csv(selection_csv)
            if not df.empty and "run_name" in df.columns:
                run_name = str(df.iloc[0]["run_name"])
        except Exception:
            pass
    return M2_SEM_CHECKPOINTS_DIR / run_name / "best_model.pth", run_name


def resolve_instance_checkpoint() -> tuple[Path | None, str]:
    """Resolve finalized Mask R-CNN checkpoint via centralized config without touching UI code."""
    if INSTANCE_CHECKPOINT_OVERRIDE:
        p = Path(INSTANCE_CHECKPOINT_OVERRIDE)
        if not p.is_absolute():
            p = REPO_ROOT / p
        return p, "config_override"

    if INSTANCE_BEST_CONFIG_CSV.is_file():
        try:
            df = pd.read_csv(INSTANCE_BEST_CONFIG_CSV)
            if not df.empty and "run_name" in df.columns:
                run_name = str(df.iloc[0]["run_name"])
                return M2_INS_CHECKPOINTS_DIR / run_name / "best_model.pth", run_name
        except Exception:
            pass

    if INSTANCE_DEFAULT_CHECKPOINT.is_file():
        return INSTANCE_DEFAULT_CHECKPOINT, "final_best_model"

    return None, "pending"


def get_checkpoint_readiness() -> dict[str, Any]:
    """Lightweight file-existence check for Overview & page status badges."""
    classical_ok = all(
        s["matrix_path"].is_file()
        and s["labels_path"].is_file()
        and (s["scaler_dir"] / "scaler_mean.npy").is_file()
        and (s["scaler_dir"] / "scaler_scale.npy").is_file()
        for s in CLASSICAL_FEATURE_SETS.values()
    )
    bovw_ok = BOVW_VOCAB_PATH.is_file()
    mrmr_ok = all(
        (MRMR_RESULTS_DIR / f"k_{k}" / "selected_indices.npy").is_file()
        and (MRMR_RESULTS_DIR / f"k_{k}" / "scaler_mean.npy").is_file()
        for k in (20, 50, 100)
    )
    cls_status = {k: spec.checkpoint_path.is_file() for k, spec in DEEP_CLASSIFIERS.items()}
    sem_path, sem_run = resolve_semantic_checkpoint()
    ins_path, ins_tag = resolve_instance_checkpoint()
    return {
        "classical_offline_ready": classical_ok and bovw_ok and mrmr_ok,
        "bovw_vocab_ready": bovw_ok,
        "mrmr_ready": mrmr_ok,
        "deep_classifiers": cls_status,
        "deep_ready_count": sum(cls_status.values()),
        "semantic_ready": sem_path.is_file(),
        "semantic_path": relative_path_str(sem_path),
        "semantic_run": sem_run,
        "instance_ready": bool(ins_path is not None and ins_path.is_file()),
        "instance_path": relative_path_str(ins_path) if ins_path else "checkpoints/milestone2/instance_segmentation/<best_run>/best_model.pth",
        "instance_tag": ins_tag,
    }


# =============================================================================
# Milestone 1: Classical Preprocessing, Features, Visualization & K-NN
# =============================================================================

@st.cache_resource(show_spinner=False)
def load_classical_bundle(feature_set: str) -> dict[str, Any]:
    """Load and cache TRAIN feature matrix, labels, and TRAIN-fitted standardization stats."""
    from src.feature_scaling import transform_features
    from src.knn_classifier import normalize_rows

    if feature_set.startswith("mrmr_"):
        k = int(feature_set.split("_")[1])
        all_spec = CLASSICAL_FEATURE_SETS["all"]
        folder = MRMR_RESULTS_DIR / f"k_{k}"
        req = [
            all_spec["matrix_path"],
            all_spec["labels_path"],
            folder / "selected_indices.npy",
            folder / "scaler_mean.npy",
            folder / "scaler_scale.npy",
        ]
        missing = [relative_path_str(p) for p in req if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing mRMR artifacts: {', '.join(missing)}")

        selected_indices = np.load(folder / "selected_indices.npy", allow_pickle=False)
        X_all = np.load(all_spec["matrix_path"], mmap_mode="r")
        X_train = np.asarray(X_all[:, selected_indices], dtype=np.float64)
        y_train = np.load(all_spec["labels_path"], allow_pickle=False)
        mean = np.load(folder / "scaler_mean.npy", allow_pickle=False)
        scale = np.load(folder / "scaler_scale.npy", allow_pickle=False)
    else:
        if feature_set not in CLASSICAL_FEATURE_SETS:
            raise KeyError(f"Unknown feature set: {feature_set}")
        spec = CLASSICAL_FEATURE_SETS[feature_set]
        mean_path = spec["scaler_dir"] / "scaler_mean.npy"
        scale_path = spec["scaler_dir"] / "scaler_scale.npy"
        req = [spec["matrix_path"], spec["labels_path"], mean_path, scale_path]
        missing = [relative_path_str(p) for p in req if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing classical artifacts: {', '.join(missing)}")

        X_train = np.load(spec["matrix_path"], allow_pickle=False).astype(np.float64)
        y_train = np.load(spec["labels_path"], allow_pickle=False)
        mean = np.load(mean_path, allow_pickle=False)
        scale = np.load(scale_path, allow_pickle=False)
        selected_indices = None

    X_train_scaled = transform_features(X_train, mean, scale)
    X_train_norm = normalize_rows(X_train_scaled)
    return {
        "X_train": X_train,
        "X_train_scaled": X_train_scaled,
        "X_train_norm": X_train_norm,
        "y_train": y_train,
        "mean": mean,
        "scale": scale,
        "selected_indices": selected_indices,
        "num_features": int(X_train.shape[1]),
    }


@st.cache_resource(show_spinner=False)
def load_bovw_vocabulary() -> np.ndarray:
    if not BOVW_VOCAB_PATH.is_file():
        raise FileNotFoundError(f"Missing BoVW vocabulary: {relative_path_str(BOVW_VOCAB_PATH)}")
    return np.load(BOVW_VOCAB_PATH, allow_pickle=False).astype(np.float32)


@st.cache_resource(show_spinner=False)
def load_vit_backbone_cached(device_str: str):
    import torch
    from src.backbone_features import create_backbone_transform, load_backbone

    device = torch.device(device_str)
    model = load_backbone(device)
    transform = create_backbone_transform()
    return model, transform, device


def get_final_m1_preprocessing_config():
    from src.handcrafted_pipeline import PreprocessingConfig

    # Verified from features/handcrafted_final/configuration.json
    return PreprocessingConfig(size=64, filter_type="gaussian", contrast_type="none", normalize=False)


def apply_preprocessing_preview(image_rgb: np.ndarray, operation: str, size: int = 64) -> tuple[np.ndarray, float]:
    """Run exact Milestone 1 preprocessing functions for visualization."""
    from src.handcrafted_pipeline import preprocess_image
    from src.preprocessing import (
        contrast_stretching,
        gaussian_filter,
        histogram_equalization,
        intensity_normalization,
        mean_filter,
        median_filter,
        resize_bilinear,
    )

    t0 = time.perf_counter()
    if operation == "final_m1":
        out = preprocess_image(image_rgb, get_final_m1_preprocessing_config())
    elif operation == "gaussian":
        out = gaussian_filter(image_rgb, kernel_size=3, sigma=1.0)
    elif operation == "mean":
        out = mean_filter(image_rgb, kernel_size=3)
    elif operation == "median":
        out = median_filter(image_rgb, kernel_size=3)
    elif operation == "equalization":
        out = histogram_equalization(image_rgb)
    elif operation == "stretch":
        out = contrast_stretching(image_rgb)
    elif operation == "normalize":
        out = intensity_normalization(image_rgb, target_mean=128.0, target_std=50.0)
    elif operation == "resize":
        out = resize_bilinear(image_rgb, size, size)
    else:
        out = image_rgb.copy()
    return out, (time.perf_counter() - t0) * 1000.0


def extract_feature_vector(
    image_rgb: np.ndarray,
    method: str,
    device_str: str = "cpu",
    allow_vit_download: bool = False,
) -> dict[str, Any]:
    """Extract features using exact Milestone 1 source code."""
    from src.bovw_features import (
        extract_bovw_features,
        extract_sift_descriptors,
        preprocess_sift_image,
    )
    from src.colour_features import extract_colour_features
    from src.glcm_features import extract_glcm_features
    from src.handcrafted_pipeline import extract_handcrafted_features, preprocess_image
    from src.hog_features import extract_hog_and_pooled
    from src.lbp_features import extract_lbp_features

    t0 = time.perf_counter()
    if method in ("colour", "lbp", "glcm", "hog", "pooled_hog", "all_handcrafted"):
        proc = preprocess_image(image_rgb, get_final_m1_preprocessing_config())
        if method == "colour":
            vec = extract_colour_features(proc, bins=16)
        elif method == "lbp":
            vec = extract_lbp_features(proc, radius=1, neighbours=8, grid_size=4)
        elif method == "glcm":
            vec = extract_glcm_features(proc, levels=16, distances=(1, 2), angles=(0, 45, 90, 135))
        elif method in ("hog", "pooled_hog"):
            hog_vec, pooled_vec = extract_hog_and_pooled(proc, cell_size=8, block_size=2, bins=9)
            vec = hog_vec if method == "hog" else pooled_vec
        else:
            vec = extract_handcrafted_features(proc)["all_handcrafted"]
        return {"vector": vec, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}

    if method == "bovw":
        vocab = load_bovw_vocabulary()
        _, gray = preprocess_sift_image(image_rgb)
        _, desc = extract_sift_descriptors(gray)
        vec = extract_bovw_features(desc, vocab)
        return {"vector": vec, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}

    if method == "backbone":
        cached, msg = check_vit_weights_cached()
        if not cached and not allow_vit_download:
            raise RuntimeError(msg)
        from src.backbone_features import extract_backbone_batch, preprocess_backbone_image

        model, transform, device = load_vit_backbone_cached(device_str)
        tensor = preprocess_backbone_image(image_rgb, transform).unsqueeze(0)
        vec = extract_backbone_batch(model, tensor, device)[0]
        return {"vector": vec, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}

    if method == "all":
        hc = extract_feature_vector(image_rgb, "all_handcrafted", device_str=device_str)
        vit = extract_feature_vector(
            image_rgb, "backbone", device_str=device_str, allow_vit_download=allow_vit_download
        )
        bovw = extract_feature_vector(image_rgb, "bovw", device_str=device_str)
        vec = np.concatenate([hc["vector"], vit["vector"], bovw["vector"]]).astype(np.float32)
        return {"vector": vec, "elapsed_ms": hc["elapsed_ms"] + vit["elapsed_ms"] + bovw["elapsed_ms"]}

    raise ValueError(f"Unsupported feature method: {method}")


def compute_feature_visualizations(image_rgb: np.ndarray, viz_type: str) -> dict[str, Any]:
    """Visualization-only helpers wrapping exact src/ Milestone 1 functions."""
    from src.bovw_features import (
        extract_bovw_features,
        extract_sift_descriptors,
        preprocess_sift_image,
    )
    from src.colour_features import colour_histogram
    from src.handcrafted_pipeline import preprocess_image
    from src.hog_features import compute_hog
    from src.lbp_features import calculate_lbp_map, lbp_histogram

    proc = preprocess_image(image_rgb, get_final_m1_preprocessing_config())

    if viz_type == "colour":
        hsv = cv2.cvtColor(proc, cv2.COLOR_RGB2HSV)
        return {
            "preprocessed": proc,
            "hist_r": colour_histogram(proc[:, :, 0], 16, 256),
            "hist_g": colour_histogram(proc[:, :, 1], 16, 256),
            "hist_b": colour_histogram(proc[:, :, 2], 16, 256),
            "hist_h": colour_histogram(hsv[:, :, 0], 16, 180),
        }

    if viz_type == "lbp":
        gray = cv2.cvtColor(proc, cv2.COLOR_RGB2GRAY)
        lbp_map = calculate_lbp_map(gray, radius=1, neighbours=8)
        norm = (lbp_map.astype(np.float32) / 9.0 * 255.0).clip(0, 255).astype(np.uint8)
        lbp_rgb = cv2.cvtColor(cv2.applyColorMap(norm, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)
        return {
            "preprocessed": proc,
            "lbp_rgb": lbp_rgb,
            "hist": lbp_histogram(lbp_map, neighbours=8),
        }

    if viz_type == "hog":
        mag, _, cell_hists, _ = compute_hog(proc, cell_size=8, block_size=2, bins=9)
        cells_y, cells_x, bins = cell_hists.shape
        scale = 5
        canvas = np.full((cells_y * 8 * scale, cells_x * 8 * scale, 3), (20, 43, 58), dtype=np.uint8)
        max_val = float(cell_hists.max()) or 1.0
        radius = 8 * scale * 0.44
        bin_w = np.pi / bins
        for cy in range(cells_y):
            for cx in range(cells_x):
                ccx = int((cx + 0.5) * 8 * scale)
                ccy = int((cy + 0.5) * 8 * scale)
                for b in range(bins):
                    strength = float(cell_hists[cy, cx, b]) / max_val
                    if strength < 0.08:
                        continue
                    angle = (b + 0.5) * bin_w
                    dx = int(np.cos(angle) * radius * min(1.0, strength * 1.35))
                    dy = int(np.sin(angle) * radius * min(1.0, strength * 1.35))
                    intensity = int(np.clip(85 + 170 * strength, 0, 255))
                    cv2.line(canvas, (ccx - dx, ccy - dy), (ccx + dx, ccy + dy), (20, intensity, int(intensity * 0.92)), 1, cv2.LINE_AA)
        return {"preprocessed": proc, "hog_rgb": canvas, "magnitude": mag}

    if viz_type == "sift":
        vocab = load_bovw_vocabulary()
        resized, gray = preprocess_sift_image(image_rgb)
        keypoints, descriptors = extract_sift_descriptors(gray)
        hist = extract_bovw_features(descriptors, vocab)
        vis_bgr = cv2.drawKeypoints(
            cv2.cvtColor(resized, cv2.COLOR_RGB2BGR),
            keypoints,
            None,
            color=(136, 148, 13),  # BGR for #0D9488 teal
            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
        )
        return {
            "keypoint_rgb": cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB),
            "hist": hist,
            "num_keypoints": len(keypoints),
            "non_zero_words": int(np.count_nonzero(hist)),
        }

    raise ValueError(f"Unsupported visualization type: {viz_type}")


def predict_with_neighbours(
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    query_raw: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
    k: int = 9,
    metric: str = "cosine",
    X_train_scaled: np.ndarray | None = None,
    X_train_norm: np.ndarray | None = None,
) -> dict[str, Any]:
    """Exact TRAIN-standardized 1-NN/K-NN matching src/knn_classifier.py tie-breaking."""
    from src.feature_scaling import transform_features
    from src.knn_classifier import normalize_rows

    t0 = time.perf_counter()
    if X_train_scaled is None:
        X_train_scaled = transform_features(X_train_raw, mean, scale)
    q_scaled = transform_features(np.asarray(query_raw, dtype=np.float64).reshape(1, -1), mean, scale)

    if metric == "euclidean":
        diff = X_train_scaled - q_scaled[0]
        distances = np.sqrt(np.maximum(np.sum(diff ** 2, axis=1), 0.0))
    elif metric == "cosine":
        norm_train = X_train_norm if X_train_norm is not None else normalize_rows(X_train_scaled)
        norm_q = normalize_rows(q_scaled)[0]
        distances = 1.0 - np.clip(norm_train @ norm_q, -1.0, 1.0)
    else:
        raise ValueError(f"Unsupported distance metric: {metric}")

    order = np.argsort(distances, kind="stable")[:k]
    nn_labels = y_train[order]
    nn_distances = distances[order]

    classes, _ = np.unique(y_train, return_inverse=True)
    nn_encoded = np.searchsorted(classes, nn_labels)
    votes = np.zeros(len(classes), dtype=np.int32)
    np.add.at(votes, nn_encoded, 1)

    max_votes = int(votes.max())
    win_pos = int(np.argmax(votes[nn_encoded] == max_votes))
    pred_cid = int(nn_labels[win_pos])

    vote_summary = []
    for c_idx in np.flatnonzero(votes > 0):
        cid = int(classes[c_idx])
        cnt = int(votes[c_idx])
        first_pos = int(np.flatnonzero(nn_labels == cid)[0])
        vote_summary.append({
            "class_id": cid,
            "votes": cnt,
            "vote_share": cnt / float(k),
            "nearest_rank": first_pos + 1,
            "nearest_distance": float(nn_distances[first_pos]),
        })
    vote_summary.sort(key=lambda r: (-r["votes"], r["nearest_rank"]))

    return {
        "predicted_class_id": pred_cid,
        "train_indices": [int(x) for x in order],
        "neighbour_labels": [int(x) for x in nn_labels],
        "neighbour_distances": [float(x) for x in nn_distances],
        "vote_summary": vote_summary,
        "nn_time_ms": (time.perf_counter() - t0) * 1000.0,
        "k": int(k),
        "metric": metric,
    }


def run_classical_prediction(
    image_rgb: np.ndarray,
    feature_set: str,
    classifier_type: str,
    k: int = 9,
    metric: str = "cosine",
    device_str: str = "cpu",
    allow_vit_download: bool = False,
) -> dict[str, Any]:
    """End-to-end Milestone 1 inference: preprocess -> extract -> select -> scale -> NN."""
    bundle = load_classical_bundle(feature_set)
    extract_key = "all" if feature_set.startswith("mrmr_") else feature_set
    feat = extract_feature_vector(
        image_rgb, extract_key, device_str=device_str, allow_vit_download=allow_vit_download
    )
    query_vec = feat["vector"]
    if bundle["selected_indices"] is not None:
        query_vec = query_vec[bundle["selected_indices"]]

    eff_k = 1 if classifier_type == "1-NN" else int(k)
    eff_metric = "euclidean" if classifier_type == "1-NN" else metric

    nn = predict_with_neighbours(
        bundle["X_train"],
        bundle["y_train"],
        query_vec,
        bundle["mean"],
        bundle["scale"],
        k=eff_k,
        metric=eff_metric,
        X_train_scaled=bundle["X_train_scaled"],
        X_train_norm=bundle["X_train_norm"],
    )
    return {
        **nn,
        "feature_set": feature_set,
        "classifier_type": classifier_type,
        "num_features": bundle["num_features"],
        "extraction_ms": feat["elapsed_ms"],
        "total_ms": feat["elapsed_ms"] + nn["nn_time_ms"],
    }


# =============================================================================
# Milestone 2: Deep Learning Classification
# =============================================================================

@st.cache_resource(show_spinner=False)
def load_deep_classifier(model_key: str, device_str: str):
    if model_key not in DEEP_CLASSIFIERS:
        raise KeyError(f"Unknown model key: {model_key}")
    spec: DeepClassifierSpec = DEEP_CLASSIFIERS[model_key]
    if not spec.checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint missing for {spec.display_name}: {spec.relative_checkpoint_path}"
        )

    import torch
    from src.milestone2.experiments import MODEL_BUILDERS

    ckpt = torch.load(spec.checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise RuntimeError(f"Unexpected checkpoint format: {spec.relative_checkpoint_path}")

    cfg = ckpt.get("config", {})
    if cfg.get("model_name") and cfg["model_name"] != spec.builder_key:
        raise ValueError(
            f"Checkpoint mismatch: expected {spec.builder_key}, found {cfg['model_name']}"
        )

    model = MODEL_BUILDERS[spec.builder_key](
        num_classes=int(cfg.get("num_classes", 37)),
        unfreeze_stages="all",
        dropout=float(cfg.get("dropout", 0.2)),
        pretrained=False,
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.requires_grad_(False)
    device = torch.device(device_str)
    model = model.to(device).eval()
    return {"model": model, "device": device, "spec": spec, "params": int(sum(p.numel() for p in model.parameters()))}


def run_deep_classification(image_pil: Image.Image, model_key: str, device_str: str = "cpu", top_k: int = 3) -> dict[str, Any]:
    loaded = load_deep_classifier(model_key, device_str)
    import torch
    from src.milestone2.datasets import get_classification_transform

    transform = get_classification_transform("val")
    class_map = load_class_mapping()
    tensor = transform(image_pil.convert("RGB")).unsqueeze(0).to(loaded["device"])

    t0 = time.perf_counter()
    with torch.inference_mode():
        logits = loaded["model"](tensor)
        if not torch.isfinite(logits).all().item():
            raise RuntimeError("Non-finite logits detected during model inference.")
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
    if loaded["device"].type == "cuda":
        torch.cuda.synchronize(loaded["device"])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    top_idx = np.argsort(-probs)[:top_k]
    top_preds = []
    for rank, idx in enumerate(top_idx, start=1):
        cid = int(idx) + 1  # manifest class_id is 1..37; PyTorch label is 0..36
        meta = class_map.get(cid, {"breed": f"Class {cid}", "species": "Unknown"})
        top_preds.append({
            "rank": rank,
            "class_id": cid,
            "breed": meta["breed"],
            "species": meta["species"],
            "probability": float(probs[idx]),
        })

    return {
        "display_name": loaded["spec"].display_name,
        "run_name": loaded["spec"].run_name,
        "predicted_class_id": top_preds[0]["class_id"],
        "predicted_breed": top_preds[0]["breed"],
        "species": top_preds[0]["species"],
        "confidence": top_preds[0]["probability"],
        "top_k": top_preds,
        "inference_ms": elapsed_ms,
        "device": str(loaded["device"]),
        "params": loaded["params"],
    }


# =============================================================================
# Milestone 2: Semantic Segmentation (U-Net ResNet34)
# =============================================================================

def colorize_semantic_mask(mask_hw: np.ndarray) -> np.ndarray:
    rgb = np.zeros((mask_hw.shape[0], mask_hw.shape[1], 3), dtype=np.uint8)
    for cid, info in SEMANTIC_CLASSES.items():
        rgb[mask_hw == cid] = info["rgb"]
    return rgb


def blend_overlay(image_rgb: np.ndarray, mask_rgb: np.ndarray, opacity: float) -> np.ndarray:
    alpha = float(np.clip(opacity, 0.0, 1.0))
    out = (1.0 - alpha) * image_rgb.astype(np.float32) + alpha * mask_rgb.astype(np.float32)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def parse_ground_truth_trimap(mask_pil: Image.Image) -> np.ndarray:
    """Convert Oxford trimap (1=Pet, 2=BG, 3=Border) to repo indices (0, 1, 2) at 256×256."""
    resized = mask_pil.resize((SEGMENTATION_IMAGE_SIZE, SEGMENTATION_IMAGE_SIZE), resample=Image.Resampling.NEAREST)
    arr = np.asarray(resized)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    vals = np.unique(arr)
    if np.isin(vals, [1, 2, 3]).all():
        return arr.astype(np.int64) - 1
    if np.isin(vals, [0, 1, 2]).all():
        return arr.astype(np.int64)
    raise ValueError(f"Unsupported mask pixel values {vals.tolist()}. Expected Oxford trimap {{1, 2, 3}} or {{0, 1, 2}}.")


def compute_semantic_gt_metrics(pred_hw: np.ndarray, gt_hw: np.ndarray) -> dict[str, float]:
    """Compute exact per-image IoU and pixel accuracy using src.milestone2.semantic_metrics."""
    import torch
    from src.milestone2.semantic_metrics import SemanticMetrics

    tracker = SemanticMetrics(num_classes=3, device="cpu")
    tracker.update(torch.from_numpy(pred_hw).long().unsqueeze(0), torch.from_numpy(gt_hw).long().unsqueeze(0))
    return tracker.compute()


@st.cache_resource(show_spinner=False)
def load_semantic_model(device_str: str):
    ckpt_path, run_name = resolve_semantic_checkpoint()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Semantic segmentation checkpoint missing: {relative_path_str(ckpt_path)}")

    import torch
    from src.milestone2.semantic_model import build_semantic_model

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ckpt.get("config", {})
    model = build_semantic_model(num_classes=int(cfg.get("num_classes", 3)), pretrained=False, freeze_encoder=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.requires_grad_(False)
    device = torch.device(device_str)
    model = model.to(device).eval()
    return {"model": model, "device": device, "run_name": run_name}


def run_semantic_segmentation(image_pil: Image.Image, device_str: str = "cpu") -> dict[str, Any]:
    loaded = load_semantic_model(device_str)
    import torch
    from torchvision.transforms import functional as TF

    resized_pil = image_pil.convert("RGB").resize(
        (SEGMENTATION_IMAGE_SIZE, SEGMENTATION_IMAGE_SIZE), resample=Image.Resampling.BILINEAR
    )
    resized_rgb = np.asarray(resized_pil, dtype=np.uint8)
    tensor = TF.normalize(TF.to_tensor(resized_pil), mean=IMAGENET_MEAN, std=IMAGENET_STD).unsqueeze(0).to(loaded["device"])

    t0 = time.perf_counter()
    with torch.inference_mode():
        logits = loaded["model"](tensor)
        if not torch.isfinite(logits).all().item():
            raise RuntimeError("Non-finite logits detected in semantic segmentation.")
        pred_mask = logits.argmax(dim=1)[0].detach().cpu().numpy().astype(np.uint8)
    if loaded["device"].type == "cuda":
        torch.cuda.synchronize(loaded["device"])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    color_mask = colorize_semantic_mask(pred_mask)
    return {
        "resized_rgb": resized_rgb,
        "pred_mask": pred_mask,
        "color_mask": color_mask,
        "inference_ms": elapsed_ms,
        "run_name": loaded["run_name"],
        "device": str(loaded["device"]),
    }


# =============================================================================
# Milestone 2: Instance Segmentation (Mask R-CNN ResNet50 FPN)
# =============================================================================

@st.cache_resource(show_spinner=False)
def load_instance_model(device_str: str):
    ckpt_path, source_tag = resolve_instance_checkpoint()
    if ckpt_path is None or not ckpt_path.is_file():
        raise FileNotFoundError("Instance segmentation checkpoint is pending.")

    import torch
    from src.milestone2.instance_model import (
        DEFAULT_MAX_SIZE,
        DEFAULT_MIN_SIZE,
        TRAINABLE_BACKBONE_LAYERS,
        build_instance_model,
    )

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ckpt.get("config", {})
    model = build_instance_model(
        num_classes=int(cfg.get("num_classes", 2)),
        pretrained=False,
        trainable_backbone_layers=int(cfg.get("trainable_backbone_layers", TRAINABLE_BACKBONE_LAYERS)),
        min_size=int(cfg.get("min_size", DEFAULT_MIN_SIZE)),
        max_size=int(cfg.get("max_size", DEFAULT_MAX_SIZE)),
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.requires_grad_(False)
    device = torch.device(device_str)
    model = model.to(device).eval()
    return {"model": model, "device": device, "source_tag": source_tag}


def run_instance_segmentation(
    image_pil: Image.Image,
    confidence_threshold: float = 0.50,
    mask_threshold: float = 0.50,
    overlay_opacity: float = 0.45,
    device_str: str = "cpu",
) -> dict[str, Any]:
    loaded = load_instance_model(device_str)
    import torch
    from torchvision.transforms import functional as TF

    rgb = np.asarray(image_pil.convert("RGB"), dtype=np.uint8)
    tensor = TF.to_tensor(image_pil.convert("RGB")).to(loaded["device"])

    t0 = time.perf_counter()
    with torch.inference_mode():
        outputs = loaded["model"]([tensor])[0]
    if loaded["device"].type == "cuda":
        torch.cuda.synchronize(loaded["device"])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    scores = outputs["scores"].detach().cpu().numpy()
    boxes = outputs["boxes"].detach().cpu().numpy()
    masks = outputs["masks"].detach().cpu().numpy()  # (N, 1, H, W)
    keep = scores >= float(confidence_threshold)
    scores, boxes, masks = scores[keep], boxes[keep], masks[keep]

    annotated = rgb.astype(np.float32).copy()
    detections = []
    for i in range(len(scores)):
        color = INSTANCE_COLORS_RGB[i % len(INSTANCE_COLORS_RGB)]
        mask_bin = masks[i, 0] >= float(mask_threshold)
        alpha = float(np.clip(overlay_opacity, 0.0, 1.0))
        annotated[mask_bin] = (1.0 - alpha) * annotated[mask_bin] + alpha * np.array(color, dtype=np.float32)

        x1, y1, x2, y2 = boxes[i].astype(int)
        buf = np.clip(np.round(annotated), 0, 255).astype(np.uint8)
        cv2.rectangle(buf, (x1, y1), (x2, y2), color, 2)
        tag = f"Pet #{i + 1}: {scores[i] * 100:.1f}%"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        y_top = max(0, y1 - th - 8)
        cv2.rectangle(buf, (x1, y_top), (x1 + tw + 8, y_top + th + 8), color, -1)
        cv2.putText(buf, tag, (x1 + 4, y_top + th + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
        annotated = buf.astype(np.float32)
        detections.append({
            "Instance": i + 1,
            "Class": "Pet",
            "Confidence (%)": round(float(scores[i]) * 100.0, 2),
            "Box (x1, y1, x2, y2)": f"({x1}, {y1}, {x2}, {y2})",
            "Mask Pixels": int(mask_bin.sum()),
        })

    return {
        "original_rgb": rgb,
        "annotated_rgb": np.clip(np.round(annotated), 0, 255).astype(np.uint8),
        "detections": detections,
        "num_detected": len(detections),
        "inference_ms": elapsed_ms,
        "run_name": loaded["source_tag"],
        "device": str(loaded["device"]),
    }
