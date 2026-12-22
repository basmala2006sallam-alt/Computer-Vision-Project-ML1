"""Centralized configuration and repository-relative paths for PetVision AI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


# =============================================================================
# Repository root (always resolved dynamically — never hardcoded)
# =============================================================================

REPO_ROOT = Path(__file__).resolve().parent.parent

# Core project directories
DATA_DIR = REPO_ROOT / "data"
IMAGES_DIR = DATA_DIR / "images"
ANNOTATIONS_DIR = DATA_DIR / "annotations"
TRIMAPS_DIR = ANNOTATIONS_DIR / "trimaps"
SPLITS_DIR = REPO_ROOT / "splits"
FEATURES_DIR = REPO_ROOT / "features"
RESULTS_DIR = REPO_ROOT / "results"
CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"

# Manifest & split metadata
MANIFEST_PATH = SPLITS_DIR / "dataset_manifest.csv"
SPLIT_METADATA_PATH = SPLITS_DIR / "split_metadata.json"

# Milestone 1 feature directories
HANDCRAFTED_DIR = FEATURES_DIR / "handcrafted_final"
BACKBONE_DIR = FEATURES_DIR / "backbone_final"
BOVW_DIR = FEATURES_DIR / "bovw_final"
ALL_FEATURES_DIR = FEATURES_DIR / "all_final"
BOVW_VOCAB_PATH = BOVW_DIR / "vocabulary.npy"

# Milestone 1 result directories
KNN_GRID_DIR = RESULTS_DIR / "knn_grid_search"
MRMR_RESULTS_DIR = RESULTS_DIR / "mrmr_experiments"
FINAL_EVAL_DIR = RESULTS_DIR / "final_evaluation"
COST_DIR = RESULTS_DIR / "computational_cost"

# Milestone 2 result directories
M2_RESULTS_DIR = RESULTS_DIR / "milestone2"
M2_CLS_RESULTS_DIR = M2_RESULTS_DIR / "classification"
M2_CLS_FINAL_DIR = M2_RESULTS_DIR / "classification_final"
M2_SEM_RESULTS_DIR = M2_RESULTS_DIR / "semantic_segmentation"
M2_SEM_EVAL_DIR = M2_SEM_RESULTS_DIR / "final_evaluation"
M2_SEM_FINAL_DIR = M2_SEM_RESULTS_DIR / "semantic_final"
M2_INS_RESULTS_DIR = M2_RESULTS_DIR / "instance_segmentation"
M2_INS_COMPARISON_DIR = M2_INS_RESULTS_DIR / "trial_comparison"

# Final instance segmentation results
M2_INS_FINAL_DIR = M2_INS_RESULTS_DIR / "instance_final"

M2_INS_FINAL_TABLE = (
    M2_INS_FINAL_DIR
    / "tables"
    / "table_2_3_instance_final.csv"
)

M2_INS_BENCHMARK_CSV = (
    M2_INS_FINAL_DIR
    / "benchmark"
    / "instance_inference_benchmark.csv"
)

M2_SEG_COMPARISON_DIR = (
    M2_RESULTS_DIR
    / "segmentation_comparison"
    / "test_final"
)

M2_SEG_COMPARISON_CSV = (
    M2_SEG_COMPARISON_DIR
    / "segmentation_comparison.csv"
)


# Hero preview sources (original Oxford-IIIT panels inside saved verification figures)
HERO_CAT_SOURCE = (
    M2_SEM_RESULTS_DIR / "dataset_verification" / "empty_pet_mask_examples" / "train_Egyptian_Mau_162.jpg.png"
)
HERO_DOG_SOURCE = (
    M2_SEM_RESULTS_DIR / "dataset_verification" / "empty_pet_mask_examples" / "train_saint_bernard_15.jpg.png"
)

# Milestone 2 checkpoint directories (place trained *.pth files here)
M2_CLS_CHECKPOINTS_DIR = CHECKPOINTS_DIR / "milestone2" / "classification"
M2_SEM_CHECKPOINTS_DIR = CHECKPOINTS_DIR / "milestone2" / "semantic_segmentation"
M2_INS_CHECKPOINTS_DIR = CHECKPOINTS_DIR / "milestone2" / "instance_segmentation"

# =============================================================================
# Final Instance Segmentation Checkpoint Connection
# =============================================================================
# To connect the finalized Mask R-CNN checkpoint without modifying any GUI page,
# EITHER:
#   1. Place `best_instance_configuration.csv` (with a `run_name` column) under
#      `results/milestone2/instance_segmentation/trial_comparison/` and place its
#      weights at `checkpoints/milestone2/instance_segmentation/<run_name>/best_model.pth`,
#   2. Save the checkpoint as `checkpoints/milestone2/instance_segmentation/final_best_model.pth`, OR
#   3. Set INSTANCE_CHECKPOINT_OVERRIDE below to a repository-relative path, e.g.:
#      INSTANCE_CHECKPOINT_OVERRIDE = "checkpoints/milestone2/instance_segmentation/maskrcnn_resnet50_fpn_trial_09/best_model.pth"
INSTANCE_CHECKPOINT_OVERRIDE: str | None = None
INSTANCE_DEFAULT_CHECKPOINT = M2_INS_CHECKPOINTS_DIR / "final_best_model.pth"
INSTANCE_BEST_CONFIG_CSV = M2_INS_COMPARISON_DIR / "best_instance_configuration.csv"
INSTANCE_TRIAL_RESULTS_CSV = M2_INS_COMPARISON_DIR / "instance_trial_results.csv"

# Optional device override via environment variable PETVISION_DEVICE ("auto", "cpu", "cuda")
DEFAULT_DEVICE_ENV = "PETVISION_DEVICE"

# =============================================================================
# Project Branding & Light Theme Palette
# =============================================================================

APP_NAME = "PetVision AI"
APP_SUBTITLE = "Pet Breed Recognition & Segmentation"
UNIVERSITY = "Ain Shams University"
COURSE = "CSE480 — Machine Vision"
TEAM = "Team 32"
DATASET_NAME = "Oxford-IIIT Pet Dataset"

COLORS = {
    "bg": "#F5F7FA",
    "card": "#FFFFFF",
    "primary": "#0D9488",
    "primary_dark": "#0F766E",
    "primary_soft": "#F0FDFA",
    "navy": "#142B3A",
    "navy_soft": "#EBF1F5",
    "text": "#1E293B",
    "muted": "#64748B",
    "border": "#E2E8F0",
    "amber": "#D97706",
    "amber_soft": "#FFFBEB",
    "rose": "#E11D48",
    "rose_soft": "#FFF1F2",
    "emerald": "#059669",
    "emerald_soft": "#ECFDF5",
    "indigo": "#4F46E5",
    "indigo_soft": "#EEF2FF",
}

# Semantic segmentation trimap mapping (matches src/milestone2/semantic_dataset.py)
# Original Oxford trimap PNG values: 1=Pet, 2=Background, 3=Border -> shifted to 0, 1, 2
SEMANTIC_CLASSES: dict[int, dict[str, Any]] = {
    0: {"name": "Pet", "hex": "#0D9488", "rgb": (13, 148, 136)},
    1: {"name": "Background", "hex": "#142B3A", "rgb": (20, 43, 58)},
    2: {"name": "Border", "hex": "#D97706", "rgb": (217, 119, 6)},
}

# Instance detection overlay palette (distinct accessible colors)
INSTANCE_COLORS_RGB: list[tuple[int, int, int]] = [
    (13, 148, 136),  # Teal
    (79, 70, 229),   # Indigo
    (217, 119, 6),   # Amber
    (5, 150, 105),   # Emerald
    (225, 29, 72),   # Rose
    (2, 132, 199),   # Sky
]

# ImageNet normalization constants (verified against src/milestone2/datasets.py)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
CLASSIFICATION_IMAGE_SIZE = 224
SEGMENTATION_IMAGE_SIZE = 256

# Upload settings
ALLOWED_IMAGE_TYPES = ["jpg", "jpeg", "png"]
MAX_UPLOAD_MB = 25

# Species mapping verified from splits/dataset_manifest.csv
SPECIES_MAP: dict[int, str] = {1: "Cat", 2: "Dog"}

# Compact 6-page navigation
NAV_PAGES: list[tuple[str, str, str]] = [
    ("overview", "Overview", ":material/home:"),
    ("classical", "Classical ML", ":material/grain:"),
    ("classification", "Deep Learning", ":material/psychology:"),
    ("semantic", "Semantic Segmentation", ":material/layers:"),
    ("instance", "Instance Segmentation", ":material/crop_free:"),
    ("comparison", "Model Comparison", ":material/bar_chart:"),
]


# =============================================================================
# Model Registries
# =============================================================================

@dataclass(frozen=True)
class DeepClassifierSpec:
    key: str
    display_name: str
    short_name: str
    builder_key: str
    run_name: str
    family: str

    @property
    def checkpoint_path(self) -> Path:
        return M2_CLS_CHECKPOINTS_DIR / self.run_name / "best_model.pth"

    @property
    def relative_checkpoint_path(self) -> str:
        return f"checkpoints/milestone2/classification/{self.run_name}/best_model.pth"


DEEP_CLASSIFIERS: dict[str, DeepClassifierSpec] = {
    "efficientnet_b0": DeepClassifierSpec(
        key="efficientnet_b0",
        display_name="EfficientNet-B0",
        short_name="EfficientNet-B0",
        builder_key="efficientnet_b0",
        run_name="efficientnet_b0_trial_04",
        family="CNN (MBConv)",
    ),
    "swin_tiny": DeepClassifierSpec(
        key="swin_tiny",
        display_name="Swin-Tiny",
        short_name="Swin-Tiny",
        builder_key="swin_tiny",
        run_name="swin_tiny_trial_02",
        family="Hierarchical ViT",
    ),
    "convnext_tiny_initial": DeepClassifierSpec(
        key="convnext_tiny_initial",
        display_name="ConvNeXt-Tiny",
        short_name="ConvNeXt-Tiny",
        builder_key="convnext_tiny",
        run_name="convnext_tiny_trial_04",
        family="Modern CNN",
    ),
    "convnext_tiny_tuned": DeepClassifierSpec(
        key="convnext_tiny_tuned",
        display_name="Hyperparameter-tuned ConvNeXt-Tiny",
        short_name="ConvNeXt-Tiny (Tuned)",
        builder_key="convnext_tiny",
        run_name="convnext_tiny_random_30",
        family="Modern CNN (Random Search)",
    ),
}

SEMANTIC_MODEL_RUN = "unet_resnet34_trial_01"
SEMANTIC_DEFAULT_CHECKPOINT = M2_SEM_CHECKPOINTS_DIR / SEMANTIC_MODEL_RUN / "best_model.pth"

CLASSICAL_FEATURE_SETS: dict[str, dict[str, Any]] = {
    "colour": {
        "label": "Colour Statistics & Histograms",
        "dims": 88,
        "matrix_path": HANDCRAFTED_DIR / "X_train_colour.npy",
        "labels_path": HANDCRAFTED_DIR / "y_train.npy",
        "scaler_dir": KNN_GRID_DIR / "colour",
    },
    "lbp": {
        "label": "Uniform LBP (Global + 4×4 Grid)",
        "dims": 170,
        "matrix_path": HANDCRAFTED_DIR / "X_train_lbp.npy",
        "labels_path": HANDCRAFTED_DIR / "y_train.npy",
        "scaler_dir": KNN_GRID_DIR / "lbp",
    },
    "glcm": {
        "label": "GLCM Texture Statistics",
        "dims": 40,
        "matrix_path": HANDCRAFTED_DIR / "X_train_glcm.npy",
        "labels_path": HANDCRAFTED_DIR / "y_train.npy",
        "scaler_dir": KNN_GRID_DIR / "glcm",
    },
    "hog": {
        "label": "HOG (Block-Normalized)",
        "dims": 1764,
        "matrix_path": HANDCRAFTED_DIR / "X_train_hog.npy",
        "labels_path": HANDCRAFTED_DIR / "y_train.npy",
        "scaler_dir": KNN_GRID_DIR / "hog",
    },
    "pooled_hog": {
        "label": "Pooled HOG",
        "dims": 36,
        "matrix_path": HANDCRAFTED_DIR / "X_train_pooled_hog.npy",
        "labels_path": HANDCRAFTED_DIR / "y_train.npy",
        "scaler_dir": KNN_GRID_DIR / "pooled_hog",
    },
    "all_handcrafted": {
        "label": "Handcrafted (All 5 Families)",
        "dims": 2098,
        "matrix_path": HANDCRAFTED_DIR / "X_train_all_handcrafted.npy",
        "labels_path": HANDCRAFTED_DIR / "y_train.npy",
        "scaler_dir": KNN_GRID_DIR / "all_handcrafted",
    },
    "backbone": {
        "label": "ViT-B/16 (Frozen Backbone)",
        "dims": 768,
        "matrix_path": BACKBONE_DIR / "X_train.npy",
        "labels_path": BACKBONE_DIR / "y_train.npy",
        "scaler_dir": KNN_GRID_DIR / "backbone",
    },
    "bovw": {
        "label": "BoVW (SIFT, 100 Words)",
        "dims": 100,
        "matrix_path": BOVW_DIR / "X_train.npy",
        "labels_path": BOVW_DIR / "y_train.npy",
        "scaler_dir": KNN_GRID_DIR / "bovw",
    },
    "all": {
        "label": "ALL (Handcrafted + ViT + BoVW)",
        "dims": 2966,
        "matrix_path": ALL_FEATURES_DIR / "X_train.npy",
        "labels_path": ALL_FEATURES_DIR / "y_train.npy",
        "scaler_dir": KNN_GRID_DIR / "all",
    },
}

MRMR_FEATURE_COUNTS = (20, 50, 100)


def relative_path_str(path: Path) -> str:
    """Return a clean POSIX repository-relative string when inside REPO_ROOT."""
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name
