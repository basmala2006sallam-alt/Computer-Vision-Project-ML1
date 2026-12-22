"""Shared utilities: read-only result loaders, UI helpers, and persistent image uploads."""

from __future__ import annotations

import hashlib
import html
import io
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from gui.config import (
    ALL_FEATURES_DIR,
    ALLOWED_IMAGE_TYPES,
    APP_NAME,
    APP_SUBTITLE,
    BACKBONE_DIR,
    BOVW_DIR,
    COLORS,
    COST_DIR,
    COURSE,
    FINAL_EVAL_DIR,
    HANDCRAFTED_DIR,
    HERO_CAT_SOURCE,
    HERO_DOG_SOURCE,
    INSTANCE_BEST_CONFIG_CSV,
    INSTANCE_TRIAL_RESULTS_CSV,
    KNN_GRID_DIR,
    M2_CLS_FINAL_DIR,
    M2_SEM_EVAL_DIR,
    M2_SEM_FINAL_DIR,
    M2_SEM_RESULTS_DIR,
    MANIFEST_PATH,
    MAX_UPLOAD_MB,
    MRMR_RESULTS_DIR,
    SEMANTIC_CLASSES,
    SPECIES_MAP,
    SPLIT_METADATA_PATH,
    TEAM,
    UNIVERSITY,
)


# =============================================================================
# Safe read-only JSON / CSV loaders
# =============================================================================

def _read_json(path: Path) -> Any | None:
    if not path.is_file():
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def _read_csv(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def load_split_metadata() -> dict[str, Any] | None:
    return _read_json(SPLIT_METADATA_PATH)


@st.cache_data(show_spinner=False)
def load_class_mapping() -> dict[int, dict[str, Any]]:
    """Return 1-based class_id -> {class_id, zero_based_id, breed, species_id, species}."""
    df = _read_csv(MANIFEST_PATH)
    if df is None or df.empty:
        return {}
    cols = df[["class_id", "breed", "species_id"]].drop_duplicates().sort_values("class_id")
    mapping: dict[int, dict[str, Any]] = {}
    for _, row in cols.iterrows():
        cid = int(row["class_id"])
        sid = int(row["species_id"])
        mapping[cid] = {
            "class_id": cid,
            "zero_based_id": cid - 1,
            "breed": str(row["breed"]),
            "species_id": sid,
            "species": SPECIES_MAP.get(sid, "Unknown"),
        }
    return mapping


@st.cache_data(show_spinner=False)
def load_m1_artifacts() -> dict[str, Any]:
    return {
        "final_summary": _read_json(FINAL_EVAL_DIR / "final_summary.json"),
        "best_knn": _read_json(KNN_GRID_DIR / "best_knn_settings.json"),
        "best_mrmr": _read_json(MRMR_RESULTS_DIR / "best_mrmr_settings.json"),
        "table_1_2": _read_csv(FINAL_EVAL_DIR / "table_1_2_feature_sets_final.csv"),
        "table_1_4": _read_csv(FINAL_EVAL_DIR / "table_1_4_mrmr_final.csv"),
        "handcrafted_cfg": _read_json(HANDCRAFTED_DIR / "configuration.json"),
        "bovw_cfg": _read_json(BOVW_DIR / "configuration.json"),
        "backbone_cfg": _read_json(BACKBONE_DIR / "configuration.json"),
        "all_ranges": _read_json(ALL_FEATURES_DIR / "feature_ranges.json"),
        "hardware": _read_json(COST_DIR / "hardware.json"),
    }


@st.cache_data(show_spinner=False)
def load_m2_classification_tables() -> dict[str, Any]:
    tdir = M2_CLS_FINAL_DIR / "tables"
    return {
        "table_2_1_complete": _read_csv(tdir / "table_2_1_classifiers_complete.csv"),
        "table_2_1_ml2": _read_csv(tdir / "table_2_1_classifiers_ml2.csv"),
        "table_2_4_selected": _read_csv(tdir / "table_2_4_selected_configuration.csv"),
    }


@st.cache_data(show_spinner=False)
def load_m2_semantic_tables() -> dict[str, Any]:
    return {
        "final_table": _read_csv(M2_SEM_FINAL_DIR / "tables" / "table_2_2_semantic_final.csv"),
        "val_summary": _read_csv(M2_SEM_EVAL_DIR / "val" / "summary.csv"),
        "test_summary": _read_csv(M2_SEM_EVAL_DIR / "test" / "summary.csv"),
        "test_per_class": _read_csv(M2_SEM_EVAL_DIR / "test" / "per_class_metrics.csv"),
        "best_config": _read_csv(
            M2_SEM_RESULTS_DIR / "trial_comparison" / "best_semantic_configuration.csv"
        ),
    }


@st.cache_data(show_spinner=False)
def load_m2_instance_tables() -> dict[str, Any]:
    return {
        "trial_results": _read_csv(INSTANCE_TRIAL_RESULTS_CSV),
        "best_config": _read_csv(INSTANCE_BEST_CONFIG_CSV),
    }


@st.cache_data(show_spinner=False)
def get_overview_metrics() -> dict[str, Any]:
    """Compute top-level Overview KPIs strictly from saved repository results."""
    split_meta = load_split_metadata() or {}
    cmap = load_class_mapping()
    m1 = load_m1_artifacts()
    m2_cls = load_m2_classification_tables()
    m2_sem = load_m2_semantic_tables()
    m2_ins = load_m2_instance_tables()

    train_n = split_meta.get("train_size")
    val_n = split_meta.get("val_size")
    test_n = split_meta.get("test_size")
    total_n = (
        train_n + val_n + test_n
        if all(isinstance(v, int) for v in (train_n, val_n, test_n))
        else None
    )

    cats = sum(1 for v in cmap.values() if v["species"] == "Cat")
    dogs = sum(1 for v in cmap.values() if v["species"] == "Dog")

    best_val_acc = best_val_model = best_test_acc = best_test_model = None
    df_c = m2_cls.get("table_2_1_complete")
    if df_c is not None and not df_c.empty:
        iv = df_c["VAL Accuracy (%)"].idxmax()
        best_val_acc = float(df_c.loc[iv, "VAL Accuracy (%)"])
        best_val_model = str(df_c.loc[iv, "Model"])
        it = df_c["TEST Accuracy (%)"].idxmax()
        best_test_acc = float(df_c.loc[it, "TEST Accuracy (%)"])
        best_test_model = str(df_c.loc[it, "Model"])

    sem_test_miou = sem_test_pix = None
    df_sem_t = m2_sem.get("test_summary")
    if df_sem_t is not None and not df_sem_t.empty:
        sem_test_miou = float(df_sem_t.iloc[0]["mean_iou"]) * 100.0
        sem_test_pix = float(df_sem_t.iloc[0]["pixel_accuracy"]) * 100.0

    m1_best = (m1.get("final_summary") or {}).get("best_feature_set") or {}
    mrmr_best = (m1.get("final_summary") or {}).get("best_mrmr") or {}
    ins_df = m2_ins.get("trial_results")

    return {
        "total_images": total_n,
        "train_size": train_n,
        "val_size": val_n,
        "test_size": test_n,
        "num_breeds": split_meta.get("number_of_breeds") or len(cmap),
        "num_cats": cats,
        "num_dogs": dogs,
        "best_val_acc": best_val_acc,
        "best_val_model": best_val_model,
        "best_test_acc": best_test_acc,
        "best_test_model": best_test_model,
        "m1_best_val_acc": m1_best.get("val_accuracy_percent"),
        "m1_best_test_acc": m1_best.get("test_accuracy_percent"),
        "mrmr_best_test_acc": mrmr_best.get("test_accuracy_percent"),
        "sem_test_miou": sem_test_miou,
        "sem_test_pixel_acc": sem_test_pix,
        "ins_trial_count": len(ins_df) if ins_df is not None else 0,
        "ins_best_val_mask_ap": (
            float(ins_df["best_val_mask_ap50_95"].max()) * 100.0
            if ins_df is not None and not ins_df.empty and "best_val_mask_ap50_95" in ins_df.columns
            else None
        ),
    }


def get_model_recorded_metrics(run_name: str) -> dict[str, Any] | None:
    """Look up recorded VAL/TEST metrics for one Milestone 2 classification run."""
    df = load_m2_classification_tables().get("table_2_1_complete")
    if df is None or df.empty or "Run" not in df.columns:
        return None
    sub = df[df["Run"] == run_name]
    if sub.empty:
        return None
    row = sub.iloc[0]
    return {
        "model": str(row.get("Model", run_name)),
        "val_acc": float(row["VAL Accuracy (%)"]) if pd.notna(row.get("VAL Accuracy (%)")) else None,
        "test_acc": float(row["TEST Accuracy (%)"]) if pd.notna(row.get("TEST Accuracy (%)")) else None,
        "val_f1": float(row["VAL Macro-F1"]) if pd.notna(row.get("VAL Macro-F1")) else None,
        "test_f1": float(row["TEST Macro-F1"]) if pd.notna(row.get("TEST Macro-F1")) else None,
        "params": int(row["Total Parameters"]) if pd.notna(row.get("Total Parameters")) else None,
        "inference_ms": float(row["Inference Time (ms/image)"]) if pd.notna(row.get("Inference Time (ms/image)")) else None,
        "timing_scope": str(row.get("Timing Scope", "")),
        "ckpt_mib": float(row["Checkpoint Size (MiB)"]) if pd.notna(row.get("Checkpoint Size (MiB)")) else None,
    }


def get_classical_recorded_metrics(feature_set: str, classifier_type: str) -> dict[str, Any] | None:
    """Look up recorded VAL/TEST metrics for a Milestone 1 feature set."""
    m1 = load_m1_artifacts()
    if feature_set.startswith("mrmr_"):
        k_val = int(feature_set.split("_")[1])
        df = m1.get("table_1_4")
        if df is None or df.empty:
            return None
        sub = df[df["selected_feature_count"] == k_val]
        if sub.empty:
            return None
        row = sub.iloc[0]
        return {
            "val_acc": float(row["val_accuracy_percent"]),
            "test_acc": float(row["test_accuracy_percent"]),
            "val_f1": float(row["val_macro_f1"]),
            "test_f1": float(row["test_macro_f1"]),
            "best_k": int(row["classifier_k"]),
            "best_metric": str(row["metric"]),
        }

    df = m1.get("table_1_2")
    if df is None or df.empty:
        return None
    sub = df[df["feature_set"] == feature_set]
    if sub.empty:
        return None
    row = sub.iloc[0]
    prefix = "1nn" if classifier_type == "1-NN" else "knn"
    return {
        "val_acc": float(row[f"val_{prefix}_accuracy_percent"]),
        "test_acc": float(row[f"test_{prefix}_accuracy_percent"]),
        "val_f1": float(row[f"val_{prefix}_macro_f1"]),
        "test_f1": float(row[f"test_{prefix}_macro_f1"]),
        "best_k": int(row["best_k"]),
        "best_metric": str(row["best_metric"]),
    }


# =============================================================================
# Real Hero Pet Image Loader (cropped cleanly in memory from repo figures)
# =============================================================================

@st.cache_data(show_spinner=False)
def load_hero_pet_pair() -> tuple[bytes | None, bytes | None]:
    """Extract clean cat and dog photos from saved dataset verification figures."""
    def _crop_left_panel(path: Path) -> bytes | None:
        if not path.is_file():
            return None
        try:
            with Image.open(path) as img:
                rgb = img.convert("RGB")
                arr = np.asarray(rgb)
                h, w, _ = arr.shape
                sub = arr[:, : w // 3]
                non_white = np.any(sub < 250, axis=2)
                ys = np.where(non_white.mean(axis=1) > 0.5)[0]
                if len(ys) < 50:
                    return None
                y0, y1 = int(ys[0]), int(ys[-1]) + 1
                xs = np.where(non_white[y0:y1].mean(axis=0) > 0.5)[0]
                if len(xs) < 50:
                    return None
                x0, x1 = int(xs[0]), int(xs[-1]) + 1
                crop = rgb.crop((x0, y0, x1, y1)).resize((420, 420), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                crop.save(buf, format="JPEG", quality=92)
                return buf.getvalue()
        except Exception:
            return None

    return _crop_left_panel(HERO_CAT_SOURCE), _crop_left_panel(HERO_DOG_SOURCE)


# =============================================================================
# Persistent Shared Image Uploader
# =============================================================================

def _validate_and_load_image(raw_bytes: bytes, filename: str) -> tuple[Image.Image | None, str | None]:
    if not raw_bytes:
        return None, "The uploaded file is empty."
    if len(raw_bytes) > MAX_UPLOAD_MB * 1024 * 1024:
        return None, f"File exceeds the {MAX_UPLOAD_MB} MB upload limit."
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                rgba = img.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[3])
                rgb = bg
            else:
                rgb = img.convert("RGB")
            rgb.load()
        return rgb, None
    except Exception as exc:
        return None, f"Could not decode '{filename}' as a valid image ({exc})."


def render_shared_uploader(key_prefix: str, label: str = "Upload a pet image (JPG, JPEG, or PNG)") -> tuple[Image.Image | None, str | None, str | None]:
    """Shared uploader preserving the active image across all 6 navigation pages."""
    uploaded = st.file_uploader(
        label,
        type=ALLOWED_IMAGE_TYPES,
        key=f"{key_prefix}_uploader",
        help="Your uploaded image is preserved when switching pages.",
    )
    if uploaded is not None:
        raw = uploaded.getvalue()
        digest = hashlib.sha256(raw).hexdigest()[:16]
        if st.session_state.get("pv_image_hash") != digest:
            pil_img, err = _validate_and_load_image(raw, uploaded.name)
            if err:
                st.error(err)
                return None, None, None
            st.session_state["pv_image_bytes"] = raw
            st.session_state["pv_image_name"] = uploaded.name
            st.session_state["pv_image_hash"] = digest

    stored_bytes = st.session_state.get("pv_image_bytes")
    stored_name = st.session_state.get("pv_image_name")
    stored_hash = st.session_state.get("pv_image_hash")
    if stored_bytes is None:
        return None, None, None

    pil_img, err = _validate_and_load_image(stored_bytes, stored_name or "image")
    if err:
        st.error(err)
        return None, None, None

    c_info, c_clear = st.columns([5, 1])
    with c_info:
        st.caption(
            f"Active image: **{stored_name}** · {pil_img.size[0]}×{pil_img.size[1]} px "
            f"· persisted across pages"
        )
    with c_clear:
        if st.button("Clear", key=f"{key_prefix}_clear", width="stretch"):
            for k in ("pv_image_bytes", "pv_image_name", "pv_image_hash"):
                st.session_state.pop(k, None)
            st.rerun()

    return pil_img, stored_name, stored_hash


def image_to_png_bytes(arr_rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr_rgb).save(buf, format="PNG")
    return buf.getvalue()


def format_breed_name(raw_name: str) -> str:
    """Format Oxford dataset breed label cleanly while staying faithful to the class."""
    return str(raw_name).replace("_", " ").strip()


def render_page_header(title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="pv-page-header">
            <h1 class="pv-page-title">{html.escape(title)}</h1>
            <p class="pv-page-desc">{html.escape(description)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _format_inline_code(text: str) -> str:
    escaped = html.escape(text)
    return re.sub(r"`([^`]+)`", r'<span class="pv-mono">\1</span>', escaped)


def render_notice(title: str, body: str, tone: str = "amber") -> None:
    st.markdown(
        f"""
        <div class="pv-notice {html.escape(tone)}">
            <div class="pv-notice-title">{html.escape(title)}</div>
            <div class="pv-notice-body">{_format_inline_code(body)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_semantic_legend() -> None:
    items = "".join(
        f'<span class="pv-legend-item">'
        f'<span class="pv-swatch" style="background:{info["hex"]};"></span>'
        f'{html.escape(info["name"])}'
        f'</span>'
        for info in SEMANTIC_CLASSES.values()
    )
    st.markdown(f'<div class="pv-legend">{items}</div>', unsafe_allow_html=True)


def render_footer() -> None:
    st.markdown(
        f"""
        <div class="pv-footer">
            <span><strong>{html.escape(APP_NAME)}</strong> · {html.escape(APP_SUBTITLE)}</span>
            <span>{html.escape(UNIVERSITY)} · {html.escape(COURSE)} · {html.escape(TEAM)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def navigate_to(page_key: str) -> None:
    """Switch active page cleanly via session state."""
    st.session_state["pv_page"] = page_key
    st.rerun()
