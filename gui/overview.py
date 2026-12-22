"""Page 1 — Overview: compact, light-theme landing page for PetVision AI."""

from __future__ import annotations

import streamlit as st

from gui.config import (
    APP_NAME,
    APP_SUBTITLE,
    COURSE,
    DATASET_NAME,
    DEEP_CLASSIFIERS,
    TEAM,
    UNIVERSITY,
)
from gui.inference import get_checkpoint_readiness
from gui.utils import (
    get_overview_metrics,
    load_hero_pet_pair,
    navigate_to,
    render_footer,
)


def render() -> None:
    metrics = get_overview_metrics()
    readiness = get_checkpoint_readiness()
    cat_bytes, dog_bytes = load_hero_pet_pair()

    # Hero section: compact branding + real cat & dog dataset preview
    hero_left, hero_right = st.columns([1.45, 1.0], gap="medium", vertical_alignment="center")
    with hero_left:
        st.markdown(
            f"""
            <div class="pv-hero">
                <span class="pv-hero-eyebrow">{UNIVERSITY} · {COURSE} · {TEAM}</span>
                <h1 class="pv-hero-title">{APP_NAME}</h1>
                <p class="pv-hero-sub">{APP_SUBTITLE}</p>
                <p class="pv-hero-body">
                    An academic computer vision interface for the <strong>{DATASET_NAME}</strong>,
                    bringing together classical feature-based classification (Milestone 1) and deep
                    learning classification, semantic segmentation, and instance segmentation (Milestone 2).
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with hero_right:
        img_col1, img_col2 = st.columns(2, gap="small")
        with img_col1:
            if cat_bytes is not None:
                st.image(cat_bytes, caption="Egyptian Mau (Cat)", width="stretch")
            else:
                st.markdown(
                    '<div class="pv-card"><div class="pv-card-title">Cat Sample</div>'
                    '<p class="pv-card-text">Dataset preview unavailable.</p></div>',
                    unsafe_allow_html=True,
                )
        with img_col2:
            if dog_bytes is not None:
                st.image(dog_bytes, caption="Saint Bernard (Dog)", width="stretch")
            else:
                st.markdown(
                    '<div class="pv-card"><div class="pv-card-title">Dog Sample</div>'
                    '<p class="pv-card-text">Dataset preview unavailable.</p></div>',
                    unsafe_allow_html=True,
                )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # Four key metric cards (read dynamically from saved repository results)
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    total_str = f"{metrics['total_images']:,}" if metrics["total_images"] is not None else "N/A"
    split_note = (
        f"{metrics['train_size']:,} train · {metrics['val_size']:,} val · {metrics['test_size']:,} test"
        if metrics["train_size"] is not None
        else "Split metadata missing"
    )
    breeds_str = str(metrics["num_breeds"]) if metrics["num_breeds"] else "N/A"
    species_note = f"{metrics['num_cats']} cat · {metrics['num_dogs']} dog breeds"
    val_acc_str = f"{metrics['best_val_acc']:.2f}%" if metrics["best_val_acc"] is not None else "N/A"
    val_note = metrics["best_val_model"] or "No classification table found"
    miou_str = f"{metrics['sem_test_miou']:.2f}%" if metrics["sem_test_miou"] is not None else "N/A"
    miou_note = (
        f"U-Net ResNet34 · {metrics['sem_test_pixel_acc']:.2f}% px acc"
        if metrics["sem_test_pixel_acc"] is not None
        else "Semantic evaluation missing"
    )

    with k1:
        st.markdown(
            f"""
            <div class="pv-kpi">
                <div class="pv-kpi-label">Dataset Size</div>
                <div class="pv-kpi-value">{total_str}</div>
                <div class="pv-kpi-note">{split_note}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="pv-kpi navy">
                <div class="pv-kpi-label">Pet Breeds</div>
                <div class="pv-kpi-value">{breeds_str}</div>
                <div class="pv-kpi-note">{species_note}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="pv-kpi">
                <div class="pv-kpi-label">Best Val Accuracy</div>
                <div class="pv-kpi-value">{val_acc_str}</div>
                <div class="pv-kpi-note">{val_note}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""
            <div class="pv-kpi navy">
                <div class="pv-kpi-label">Semantic Test mIoU</div>
                <div class="pv-kpi-value">{miou_str}</div>
                <div class="pv-kpi-note">{miou_note}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)

    # Milestone 1 & Milestone 2 brief descriptions
    m1_col, m2_col = st.columns(2, gap="medium")
    m1_test_str = f"{metrics['m1_best_test_acc']:.2f}%" if metrics["m1_best_test_acc"] is not None else "N/A"
    mrmr_test_str = f"{metrics['mrmr_best_test_acc']:.2f}%" if metrics["mrmr_best_test_acc"] is not None else "N/A"
    m2_test_str = f"{metrics['best_test_acc']:.2f}%" if metrics["best_test_acc"] is not None else "N/A"

    with m1_col:
        st.markdown(
            f"""
            <div class="pv-card">
                <div style="display:flex;align-items:center;justify-content:space-between;gap:0.5rem;margin-bottom:0.4rem;">
                    <div class="pv-card-title" style="margin:0;">Milestone 1 · Classical Machine Vision</div>
                    <span class="pv-pill teal">Saved Artifacts Ready</span>
                </div>
                <p class="pv-card-text">
                    Compares handcrafted descriptors (colour, LBP, GLCM, HOG, pooled HOG), frozen ViT-B/16
                    embeddings, SIFT Bag of Visual Words (100 words), feature fusion, and mRMR selection
                    paired with 1-NN and K-NN classifiers.
                </p>
                <div style="margin-top:0.65rem;display:flex;flex-wrap:wrap;gap:0.5rem;">
                    <span class="pv-pill navy">Best ViT-B/16 + K-NN: {m1_test_str} Test</span>
                    <span class="pv-pill navy">mRMR-100: {mrmr_test_str} Test</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m2_col:
        deep_pill_tone = "emerald" if readiness["deep_ready_count"] == len(DEEP_CLASSIFIERS) else "amber"
        deep_pill_text = f"{readiness['deep_ready_count']}/{len(DEEP_CLASSIFIERS)} Classifiers Ready"
        st.markdown(
            f"""
            <div class="pv-card">
                <div style="display:flex;align-items:center;justify-content:space-between;gap:0.5rem;margin-bottom:0.4rem;">
                    <div class="pv-card-title" style="margin:0;">Milestone 2 · Deep Learning &amp; Segmentation</div>
                    <span class="pv-pill {deep_pill_tone}">{deep_pill_text}</span>
                </div>
                <p class="pv-card-text">
                    Fine-tunes EfficientNet-B0, Swin-Tiny, and ConvNeXt-Tiny (with 30-trial random search)
                    for breed classification, U-Net (ResNet34) for 3-class trimap segmentation, and Mask R-CNN
                    (ResNet50 FPN) for pet instance segmentation.
                </p>
                <div style="margin-top:0.65rem;display:flex;flex-wrap:wrap;gap:0.5rem;">
                    <span class="pv-pill navy">Best Classifier: {m2_test_str} Test</span>
                    <span class="pv-pill navy">U-Net Test mIoU: {miou_str}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Quick navigation & compact live model availability check
    st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
    nav_col, status_col = st.columns([1.35, 1.0], gap="medium")

    with nav_col:
        st.markdown(
            '<div class="pv-card-title" style="margin-bottom:0.5rem;">Quick Navigation</div>',
            unsafe_allow_html=True,
        )
        b1, b2 = st.columns(2, gap="small")
        with b1:
            if st.button("Classical ML →", key="qn_classical", width="stretch"):
                navigate_to("classical")
            if st.button("Semantic Segmentation →", key="qn_semantic", width="stretch"):
                navigate_to("semantic")
        with b2:
            if st.button("Deep Learning →", key="qn_deep", width="stretch"):
                navigate_to("classification")
            if st.button("Instance Segmentation →", key="qn_instance", width="stretch"):
                navigate_to("instance")
        if st.button("Compare All Models & Results →", key="qn_comparison", width="stretch", type="primary"):
            navigate_to("comparison")

    with status_col:
        rows_html = []
        rows_html.append(
            f'<div class="pv-status-row"><span class="pv-status-name">M1 Handcrafted / BoVW / mRMR</span>'
            f'<span class="pv-pill {"emerald" if readiness["classical_offline_ready"] else "amber"}">'
            f'{"Ready" if readiness["classical_offline_ready"] else "Incomplete"}</span></div>'
        )
        rows_html.append(
            f'<div class="pv-status-row"><span class="pv-status-name">M2 Deep Classifiers</span>'
            f'<span class="pv-pill {"emerald" if readiness["deep_ready_count"] == 4 else "amber"}">'
            f'{readiness["deep_ready_count"]}/4 Checkpoints</span></div>'
        )
        rows_html.append(
            f'<div class="pv-status-row"><span class="pv-status-name">U-Net ResNet34 (Semantic)</span>'
            f'<span class="pv-pill {"emerald" if readiness["semantic_ready"] else "amber"}">'
            f'{"Ready" if readiness["semantic_ready"] else "Missing"}</span></div>'
        )
        rows_html.append(
            f'<div class="pv-status-row"><span class="pv-status-name">Mask R-CNN (Instance)</span>'
            f'<span class="pv-pill {"emerald" if readiness["instance_ready"] else "navy"}">'
            f'{"Ready" if readiness["instance_ready"] else "Pending"}</span></div>'
        )
        st.markdown(
            f"""
            <div class="pv-card" style="padding:0.9rem 1.05rem;">
                <div class="pv-card-title" style="margin-bottom:0.25rem;">Local Artifact Availability</div>
                {''.join(rows_html)}
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_footer()
