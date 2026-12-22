"""Page 4 — Semantic Segmentation (U-Net with ResNet34 encoder)."""

from __future__ import annotations

import io

import numpy as np
import streamlit as st
from PIL import Image

from gui.config import COLORS
from gui.inference import (
    blend_overlay,
    compute_semantic_gt_metrics,
    get_checkpoint_readiness,
    is_smp_available,
    is_torch_available,
    parse_ground_truth_trimap,
    run_semantic_segmentation,
)
from gui.utils import (
    image_to_png_bytes,
    load_m2_semantic_tables,
    render_footer,
    render_notice,
    render_page_header,
    render_semantic_legend,
    render_shared_uploader,
)


def render(device_str: str) -> None:
    render_page_header(
        "Semantic Segmentation",
        "Pixel-wise 3-class trimap segmentation (Pet, Background, Border) using the trained U-Net with ResNet34 encoder at 256×256 resolution.",
    )

    readiness = get_checkpoint_readiness()
    torch_ok = is_torch_available()
    smp_ok = is_smp_available()
    sem_tables = load_m2_semantic_tables()

    render_semantic_legend()
    pil_img, img_name, img_hash = render_shared_uploader("sem")

    # Optional GT trimap upload (per-image IoU / accuracy computed ONLY when supplied)
    gt_file = None
    with st.expander("Optional: Upload Ground-Truth Trimap Mask (for per-image IoU & pixel accuracy)", expanded=False):
        gt_file = st.file_uploader(
            "Oxford trimap PNG (pixel values 1=Pet, 2=Background, 3=Border)",
            type=["png"],
            key="sem_gt_upload",
        )
        st.caption("Without a ground-truth mask, image-specific IoU and pixel accuracy are never computed or fabricated.")

    c_op, c_btn = st.columns([2.2, 1.0], gap="medium")
    with c_op:
        opacity = st.slider("Overlay opacity", min_value=0.0, max_value=1.0, value=0.45, step=0.05, key="sem_opacity")
    can_infer = pil_img is not None and readiness["semantic_ready"] and torch_ok and smp_ok
    with c_btn:
        st.markdown("<div style='height:1.45rem;'></div>", unsafe_allow_html=True)
        run_clicked = st.button(
            "Run Segmentation",
            type="primary",
            width="stretch",
            disabled=not can_infer,
            key="sem_run_btn",
        )

    if not readiness["semantic_ready"]:
        render_notice(
            "U-Net ResNet34 checkpoint missing",
            f"Place the trained checkpoint at `{readiness['semantic_path']}`. "
            "No untrained or fallback weights are substituted.",
            tone="amber",
        )
    elif not (torch_ok and smp_ok):
        missing = []
        if not torch_ok:
            missing.append("PyTorch")
        if not smp_ok:
            missing.append("segmentation-models-pytorch")
        render_notice(
            "Missing segmentation dependencies",
            f"Install {', '.join(missing)} (see `GUI_SETUP.md`) to run U-Net inference.",
            tone="amber",
        )

    run_sig = (img_hash, device_str)
    if run_clicked and can_infer and pil_img is not None:
        with st.spinner("Running U-Net ResNet34 segmentation..."):
            try:
                res = run_semantic_segmentation(pil_img, device_str=device_str)
                st.session_state["sem_last_result"] = {"sig": run_sig, "data": res}
            except Exception as exc:
                st.error(f"Semantic segmentation failed: {exc}")

    # Display outputs side by side when available
    cached = st.session_state.get("sem_last_result")
    if pil_img is not None and cached and cached["sig"] == run_sig:
        res = cached["data"]
        overlay_rgb = blend_overlay(res["resized_rgb"], res["color_mask"], opacity)

        col1, col2, col3 = st.columns(3, gap="medium")
        with col1:
            st.image(res["resized_rgb"], caption="Original (256×256)", width="stretch")
        with col2:
            st.image(res["color_mask"], caption="Predicted Mask", width="stretch")
        with col3:
            st.image(overlay_rgb, caption=f"Overlay (opacity {opacity:.2f})", width="stretch")

        m_col1, m_col2, m_col3 = st.columns([1.2, 1.0, 1.0], gap="medium")
        with m_col1:
            st.metric("Inference Time", f"{res['inference_ms']:.1f} ms")
        with m_col2:
            st.download_button(
                "Download Mask (PNG)",
                data=image_to_png_bytes(res["color_mask"]),
                file_name="petvision_semantic_mask.png",
                mime="image/png",
                width="stretch",
            )
        with m_col3:
            st.download_button(
                "Download Overlay (PNG)",
                data=image_to_png_bytes(overlay_rgb),
                file_name="petvision_semantic_overlay.png",
                mime="image/png",
                width="stretch",
            )

        # Ground-truth evaluation only if user uploaded a real trimap mask
        if gt_file is not None:
            try:
                with Image.open(io.BytesIO(gt_file.getvalue())) as gt_pil:
                    gt_hw = parse_ground_truth_trimap(gt_pil)
                gt_metrics = compute_semantic_gt_metrics(res["pred_mask"], gt_hw)
                st.markdown(
                    f"""
                    <div class="pv-card">
                        <div class="pv-card-title">Per-Image Ground-Truth Evaluation</div>
                        <div style="display:flex;flex-wrap:wrap;gap:1.2rem;font-size:0.86rem;color:{COLORS['text']};">
                            <span><strong>Mean IoU:</strong> {gt_metrics['mean_iou'] * 100:.2f}%</span>
                            <span><strong>Pixel Accuracy:</strong> {gt_metrics['pixel_accuracy'] * 100:.2f}%</span>
                            <span><strong>Pet IoU:</strong> {gt_metrics['pet_iou'] * 100:.2f}%</span>
                            <span><strong>Background IoU:</strong> {gt_metrics['background_iou'] * 100:.2f}%</span>
                            <span><strong>Border IoU:</strong> {gt_metrics['border_iou'] * 100:.2f}%</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            except Exception as exc:
                st.error(f"Could not evaluate ground-truth mask: {exc}")
    elif pil_img is not None:
        c_prev, c_info = st.columns([1.0, 1.3], gap="large")
        with c_prev:
            st.image(pil_img, caption=f"Input Image · {img_name}", width="stretch")
        with c_info:
            render_notice(
                "Waiting for segmentation checkpoint" if not can_infer else "Ready to segment",
                "Predicted mask and overlay outputs appear here side by side once U-Net ResNet34 runs."
                if can_infer
                else "Provide the trained U-Net ResNet34 checkpoint and required PyTorch packages to enable live segmentation.",
                tone="navy",
            )

    # Recorded model test metrics (strictly from saved evaluation CSV)
    test_df = sem_tables.get("test_summary")
    if test_df is not None and not test_df.empty:
        row = test_df.iloc[0]
        st.markdown(
            f"""
            <div class="pv-card" style="margin-top:0.5rem;">
                <div class="pv-card-title">Recorded U-Net ResNet34 TEST Set Evaluation ({int(row['number_of_images']):,} images)</div>
                <div style="display:flex;flex-wrap:wrap;gap:0.9rem 1.8rem;font-size:0.86rem;color:{COLORS['text']};margin-top:0.3rem;">
                    <span><strong>Mean IoU:</strong> {float(row['mean_iou']) * 100:.2f}%</span>
                    <span><strong>Pixel Accuracy:</strong> {float(row['pixel_accuracy']) * 100:.2f}%</span>
                    <span><strong>Pet IoU:</strong> {float(row['pet_iou']) * 100:.2f}%</span>
                    <span><strong>Background IoU:</strong> {float(row['background_iou']) * 100:.2f}%</span>
                    <span><strong>Border IoU:</strong> {float(row['border_iou']) * 100:.2f}%</span>
                    <span><strong>Forward Time:</strong> {float(row['inference_time_ms_per_image']):.2f} ms/img</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_footer()
