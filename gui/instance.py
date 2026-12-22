"""Page 5 — Instance Segmentation (Mask R-CNN with ResNet50 FPN)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from gui.inference import (
    get_checkpoint_readiness,
    is_torch_available,
    run_instance_segmentation,
)
from gui.utils import (
    image_to_png_bytes,
    load_m2_instance_tables,
    render_footer,
    render_notice,
    render_page_header,
    render_shared_uploader,
)




from gui.final_results import (
    instance_results_available,
    render_final_instance_results,
    render_instance_figures,
)

def render(device_str: str) -> None:
    render_page_header(
        "Instance Segmentation",
        "Pet detection, bounding boxes, and per-instance masks using Mask R-CNN (ResNet50 FPN) at original aspect-preserving resolution.",
    )

    readiness = get_checkpoint_readiness()
    torch_ok = is_torch_available()
    ins_tables = load_m2_instance_tables()

    if not readiness["instance_ready"]:
        render_notice(
            "Instance segmentation checkpoint missing",
            "The selected trained Mask R-CNN checkpoint "
            "must be available locally to run inference. "
            "See GUI_SETUP.md for checkpoint locations.",
            tone="amber",
        )

    elif not torch_ok:
        render_notice(
            "PyTorch is not installed",
            "Install PyTorch and Torchvision (see `GUI_SETUP.md`) to run Mask R-CNN inference.",
            tone="amber",
        )

    pil_img, img_name, img_hash = render_shared_uploader("ins")

    c_conf, c_btn = st.columns([2.2, 1.0], gap="medium")
    with c_conf:
        conf_thresh = st.slider(
            "Confidence threshold",
            min_value=0.10,
            max_value=0.95,
            value=0.50,
            step=0.05,
            key="ins_conf",
        )
    can_infer = pil_img is not None and readiness["instance_ready"] and torch_ok
    with c_btn:
        st.markdown("<div style='height:1.45rem;'></div>", unsafe_allow_html=True)
        run_clicked = st.button(
            "Run Segmentation",
            type="primary",
            width="stretch",
            disabled=not can_infer,
            key="ins_run_btn",
        )

    run_sig = (img_hash, round(conf_thresh, 2), device_str)
    if run_clicked and can_infer and pil_img is not None:
        with st.spinner("Running Mask R-CNN inference..."):
            try:
                res = run_instance_segmentation(
                    pil_img,
                    confidence_threshold=conf_thresh,
                    mask_threshold=0.50,
                    overlay_opacity=0.45,
                    device_str=device_str,
                )
                st.session_state["ins_last_result"] = {"sig": run_sig, "data": res}
            except Exception as exc:
                st.error(f"Instance segmentation failed: {exc}")

    cached = st.session_state.get("ins_last_result")
    if pil_img is not None and cached and cached["sig"] == run_sig:
        res = cached["data"]
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            st.image(res["original_rgb"], caption="Original Image", width="stretch")
        with c2:
            st.image(res["annotated_rgb"], caption=f"Annotated Output ({res['num_detected']} detected)", width="stretch")

        m1, m2, m3 = st.columns([1.0, 1.0, 1.2], gap="medium")
        with m1:
            st.metric("Detected Pets", str(res["num_detected"]))
        with m2:
            st.metric("Inference Time", f"{res['inference_ms']:.1f} ms")
        with m3:
            st.download_button(
                "Download Annotated Image (PNG)",
                data=image_to_png_bytes(res["annotated_rgb"]),
                file_name="petvision_instance_annotated.png",
                mime="image/png",
                width="stretch",
            )

        if res["detections"]:
            st.dataframe(pd.DataFrame(res["detections"]), width="stretch", hide_index=True)
        else:
            st.info("No pet instances exceeded the selected confidence threshold.")
    elif pil_img is not None:
        c1, c2 = st.columns([1.0, 1.25], gap="large")
        with c1:
            st.image(pil_img, caption=f"Input Image · {img_name}", width="stretch")
        with c2:
            render_notice(
                "Annotated output unavailable: checkpoint missing"
                if not readiness["instance_ready"]
                else "Ready to detect pet instances",
                "Bounding boxes, instance masks, and detection confidence scores will appear here side by side."
                if readiness["instance_ready"]
                else "Trained checkpoint missing. No mock boxes or masks are rendered.",
                tone="navy",
            )

    # Final recorded evaluation
    final_available = render_final_instance_results()

    # Validation experiment history
    trials_df = ins_tables.get("trial_results")

    if trials_df is not None and not trials_df.empty:

        with st.expander(
            f"Validation Experiment History "
            f"({len(trials_df)} completed trials)",
            expanded=False
        ):

            cols = [
                c for c in [
                    "trial",
                    "run_name",
                    "resolution",
                    "best_epoch",
                    "best_val_mask_ap50_95",
                    "best_val_box_ap50_95"
                ]
                if c in trials_df.columns
            ]

            disp = trials_df[cols].copy()

            for ap_col in [
                "best_val_mask_ap50_95",
                "best_val_box_ap50_95"
            ]:

                if ap_col in disp.columns:

                    disp[ap_col] = (
                        disp[ap_col] * 100
                    ).round(2)

            disp = disp.rename(columns={
                "trial": "Trial",
                "run_name": "Run",
                "resolution": "Resolution",
                "best_epoch": "Best Epoch",
                "best_val_mask_ap50_95":
                    "VAL Mask AP50:95 (%)",
                "best_val_box_ap50_95":
                    "VAL Box AP50:95 (%)"
            })

            st.caption(
                "Model selection uses validation results."
            )

            if final_available:

                st.caption(
                    "Final TEST evaluation completed."
                )

            st.dataframe(
                disp,
                width="stretch",
                hide_index=True
            )

    render_instance_figures()

    render_footer()
