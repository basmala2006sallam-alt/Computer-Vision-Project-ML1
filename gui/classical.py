"""Page 2 — Classical Machine Learning (Milestone 1)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from gui.config import COLORS
from gui.inference import (
    apply_preprocessing_preview,
    check_vit_weights_cached,
    compute_feature_visualizations,
    is_torch_available,
    run_classical_prediction,
)
from gui.styles import apply_plotly_theme
from gui.utils import (
    format_breed_name,
    get_classical_recorded_metrics,
    load_class_mapping,
    load_m1_artifacts,
    render_footer,
    render_notice,
    render_page_header,
    render_shared_uploader,
)


METHOD_OPTIONS = {
    "Handcrafted": "all_handcrafted",
    "ViT-B/16": "backbone",
    "BoVW": "bovw",
    "ALL": "all",
    "mRMR": "mrmr_100",
}

HANDCRAFTED_SUBFAMILIES = {
    "All Handcrafted (2,098)": "all_handcrafted",
    "Colour (88)": "colour",
    "Uniform LBP (170)": "lbp",
    "GLCM (40)": "glcm",
    "HOG (1,764)": "hog",
    "Pooled HOG (36)": "pooled_hog",
}


def _lookup_best_settings(feature_set: str, m1: dict) -> tuple[int, str]:
    if feature_set.startswith("mrmr_"):
        bm = m1.get("best_mrmr") or {}
        return int(bm.get("classifier_k", 15)), str(bm.get("metric", "cosine"))
    best_knn = m1.get("best_knn") or {}
    entry = best_knn.get(feature_set) or {}
    return int(entry.get("k", 9)), str(entry.get("metric", "cosine"))


def render(device_str: str) -> None:
    render_page_header(
        "Classical Machine Learning",
        "Milestone 1 inference reusing saved TRAIN standardization statistics, BoVW vocabulary, mRMR indices, and nearest-neighbour classifiers.",
    )

    m1 = load_m1_artifacts()
    class_map = load_class_mapping()
    torch_ok = is_torch_available()
    vit_cached, vit_msg = check_vit_weights_cached()

    pil_img, img_name, img_hash = render_shared_uploader("cl")

    # Main compact control bar
    c1, c2, c3 = st.columns([1.4, 1.0, 1.0], gap="medium")
    with c1:
        method_label = st.selectbox(
            "Feature extraction method",
            list(METHOD_OPTIONS.keys()),
            index=1,  # Default to best validation-selected ViT-B/16
            key="cl_method_label",
        )
    with c2:
        classifier_type = st.radio(
            "Classifier",
            ["K-NN", "1-NN"],
            horizontal=True,
            key="cl_classifier",
        )
    with c3:
        st.markdown("<div style='height:1.55rem;'></div>", unsafe_allow_html=True)
        base_feature_set = METHOD_OPTIONS[method_label]
        needs_vit_preview = base_feature_set in ("backbone", "all") or base_feature_set.startswith("mrmr_")
        can_run_base = pil_img is not None and (not needs_vit_preview or torch_ok)
        predict_clicked = st.button(
            "Predict Breed",
            type="primary",
            width="stretch",
            disabled=not can_run_base,
            key="cl_predict_btn",
        )

    # Resolve defaults from saved VAL-selected results
    feature_set = base_feature_set
    override_k = None
    override_metric = None
    allow_vit_download = False

    with st.expander("Advanced Settings (validation-selected defaults applied automatically)", expanded=False):
        adv_l, adv_r = st.columns(2, gap="medium")
        with adv_l:
            if method_label == "Handcrafted":
                sub_lbl = st.selectbox(
                    "Handcrafted descriptor family",
                    list(HANDCRAFTED_SUBFAMILIES.keys()),
                    index=0,
                    key="cl_hc_sub",
                )
                feature_set = HANDCRAFTED_SUBFAMILIES[sub_lbl]
            elif method_label == "mRMR":
                mrmr_k = st.radio(
                    "mRMR selected feature count",
                    [100, 50, 20],
                    horizontal=True,
                    index=0,
                    key="cl_mrmr_k",
                )
                feature_set = f"mrmr_{mrmr_k}"
            else:
                st.caption("Using full saved representation with its TRAIN-fitted scaler.")

        default_k, default_metric = _lookup_best_settings(feature_set, m1)
        with adv_r:
            if classifier_type == "K-NN":
                k_choices = [3, 5, 9, 15]
                k_idx = k_choices.index(default_k) if default_k in k_choices else 2
                override_k = st.selectbox(
                    f"Neighbours (K) — VAL default: {default_k}",
                    k_choices,
                    index=k_idx,
                    key=f"cl_k_{feature_set}",
                )
                m_choices = ["cosine", "euclidean"]
                m_idx = m_choices.index(default_metric) if default_metric in m_choices else 0
                override_metric = st.selectbox(
                    f"Distance metric — VAL default: {default_metric}",
                    m_choices,
                    index=m_idx,
                    key=f"cl_metric_{feature_set}",
                )
            else:
                st.caption("1-NN uses **K = 1** with **Euclidean** distance, matching Milestone 1 evaluation.")

        if needs_vit_preview and torch_ok and not vit_cached:
            allow_vit_download = st.checkbox(
                "Allow downloading ViT-B/16 IMAGENET1K_V1 weights (~330 MiB) from Torch Hub",
                value=False,
                key="cl_allow_vit_dl",
            )

    default_k, default_metric = _lookup_best_settings(feature_set, m1)
    eff_k = 1 if classifier_type == "1-NN" else int(override_k or default_k)
    eff_metric = "euclidean" if classifier_type == "1-NN" else str(override_metric or default_metric)

    # Clear notice about ViT availability without breaking offline methods
    needs_vit = feature_set in ("backbone", "all") or feature_set.startswith("mrmr_")
    if needs_vit and not torch_ok:
        render_notice(
            "PyTorch required for ViT-B/16, ALL, and mRMR live inference",
            "PyTorch is not installed in this environment. Switch Feature extraction method to "
            "`Handcrafted` or `BoVW` to run full offline classification immediately, or install "
            "PyTorch/Torchvision per `GUI_SETUP.md`.",
            tone="amber",
        )
    elif needs_vit and not vit_cached and not allow_vit_download:
        render_notice(
            "ViT-B/16 weights not cached locally",
            f"{vit_msg} Enable the download checkbox in Advanced Settings, or switch to `Handcrafted` or `BoVW`.",
            tone="amber",
        )

    # Recorded config caption
    rec = get_classical_recorded_metrics(feature_set, classifier_type)
    cfg_summary = f"Active settings: **`{feature_set}`** · **`{classifier_type}`** · K=**{eff_k}** · **{eff_metric}**"
    if rec is not None:
        cfg_summary += (
            f" · Recorded VAL: **{rec['val_acc']:.2f}%** · Recorded TEST: **{rec['test_acc']:.2f}%**"
        )
    st.caption(cfg_summary)

    # Run inference when requested (with staleness protection)
    run_sig = (img_hash, feature_set, classifier_type, eff_k, eff_metric)
    if predict_clicked and pil_img is not None:
        if needs_vit and not vit_cached and not allow_vit_download:
            st.warning("ViT-B/16 weights are not cached locally. Enable download in Advanced Settings first.")
        else:
            with st.spinner("Extracting features and querying TRAIN nearest neighbours..."):
                try:
                    img_rgb = np.asarray(pil_img, dtype=np.uint8)
                    res = run_classical_prediction(
                        img_rgb,
                        feature_set=feature_set,
                        classifier_type=classifier_type,
                        k=eff_k,
                        metric=eff_metric,
                        device_str=device_str,
                        allow_vit_download=allow_vit_download,
                    )
                    st.session_state["cl_last_result"] = {"sig": run_sig, "data": res}
                except Exception as exc:
                    st.error(f"Classical inference failed: {exc}")

    # Side-by-side input preview & prediction result
    if pil_img is not None:
        left_col, right_col = st.columns([1.0, 1.2], gap="large", vertical_alignment="top")
        with left_col:
            st.image(pil_img, caption=f"Input Image · {img_name}", width="stretch")

        with right_col:
            cached_res = st.session_state.get("cl_last_result")
            if cached_res and cached_res["sig"] == run_sig:
                res = cached_res["data"]
                pred_meta = class_map.get(res["predicted_class_id"], {"breed": f"Class {res['predicted_class_id']}", "species": "Unknown"})
                breed_display = format_breed_name(pred_meta["breed"])
                species = pred_meta["species"]
                sp_tone = "teal" if species == "Cat" else "navy"
                top_votes = res["vote_summary"][0]["votes"]

                st.markdown(
                    f"""
                    <div class="pv-result-card">
                        <div class="pv-result-label">Predicted Breed ({res['classifier_type']})</div>
                        <div class="pv-result-breed">{breed_display}</div>
                        <div style="display:flex;flex-wrap:wrap;gap:0.45rem;align-items:center;">
                            <span class="pv-pill {sp_tone}">Species: {species}</span>
                            <span class="pv-pill teal">{top_votes}/{res['k']} Neighbour Votes</span>
                            <span class="pv-pill navy">Class ID: {res['predicted_class_id']}</span>
                        </div>
                        <div class="pv-result-meta">
                            <span>Features: <strong>{res['num_features']:,}</strong></span>
                            <span>Extraction: <strong>{res['extraction_ms']:.1f} ms</strong></span>
                            <span>NN Search: <strong>{res['nn_time_ms']:.2f} ms</strong></span>
                            <span>Total: <strong>{res['total_ms']:.1f} ms</strong></span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Neighbour voting bar chart (raw vote counts, NOT calibrated probabilities)
                votes_df = pd.DataFrame([
                    {
                        "Breed": format_breed_name(class_map.get(v["class_id"], {}).get("breed", f"Class {v['class_id']}")),
                        "Votes": v["votes"],
                        "Nearest Distance": v["nearest_distance"],
                    }
                    for v in res["vote_summary"][:6]
                ])
                fig = go.Figure(
                    go.Bar(
                        x=votes_df["Votes"],
                        y=votes_df["Breed"],
                        orientation="h",
                        marker_color=COLORS["primary"],
                        text=votes_df["Votes"].astype(str) + f" / {res['k']}",
                        textposition="outside",
                        hovertemplate="<b>%{y}</b><br>Votes: %{x}/" + str(res["k"]) + "<extra></extra>",
                    )
                )
                fig.update_yaxes(autorange="reversed", title=None)
                fig.update_xaxes(title="Raw Neighbour Votes (not probabilities)", dtick=1, range=[0, max(res["k"], 1) + 0.8])
                apply_plotly_theme(fig, height=max(200, 44 * len(votes_df) + 72))
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

                if rec is not None:
                    st.caption(
                        f"Reference accuracy on dataset splits (separate from single-image votes): "
                        f"VAL **{rec['val_acc']:.2f}%** · TEST **{rec['test_acc']:.2f}%**"
                    )
            elif cached_res:
                render_notice(
                    "Settings or image changed",
                    "Click `Predict Breed` to compute an updated prediction for the current image and configuration.",
                    tone="navy",
                )
            else:
                render_notice(
                    "Ready to classify",
                    "Click `Predict Breed` to run the exact Milestone 1 preprocessing, feature extraction, TRAIN-fitted standardization, and nearest-neighbour voting.",
                    tone="teal",
                )

        # K nearest neighbour table when prediction is fresh
        cached_res = st.session_state.get("cl_last_result")
        if cached_res and cached_res["sig"] == run_sig:
            res = cached_res["data"]
            with st.expander(f"Inspect {res['k']} Nearest TRAIN Neighbours", expanded=False):
                nn_rows = []
                for rank, (tidx, cid, dist) in enumerate(
                    zip(res["train_indices"], res["neighbour_labels"], res["neighbour_distances"]),
                    start=1,
                ):
                    meta = class_map.get(cid, {"breed": f"Class {cid}", "species": "Unknown"})
                    nn_rows.append({
                        "Rank": rank,
                        "Class ID": cid,
                        "Breed": format_breed_name(meta["breed"]),
                        "Species": meta["species"],
                        f"Distance ({res['metric']})": round(dist, 5),
                        "TRAIN Row Index": tidx,
                    })
                st.dataframe(pd.DataFrame(nn_rows), width="stretch", hide_index=True)

        # Optional expandable preprocessing & feature visualization section
        with st.expander("Preprocessing & Feature Visualization (Milestone 1)", expanded=False):
            img_rgb = np.asarray(pil_img, dtype=np.uint8)
            tab_prep, tab_feat = st.tabs(["Preprocessing Preview", "Feature Visualizations"])

            with tab_prep:
                op_map = {
                    "Final M1 Selected (64×64 Gaussian)": "final_m1",
                    "Gaussian Filter (3×3, σ=1.0)": "gaussian",
                    "Mean Filter (3×3)": "mean",
                    "Median Filter (3×3)": "median",
                    "Histogram Equalization": "equalization",
                    "Contrast Stretching": "stretch",
                    "Intensity Normalization": "normalize",
                    "Resize (Bilinear)": "resize",
                }
                p_col1, p_col2 = st.columns([1.4, 1.0])
                with p_col1:
                    op_label = st.selectbox("Operation", list(op_map.keys()), key="cl_prep_op")
                with p_col2:
                    r_size = 64
                    if op_map[op_label] == "resize":
                        r_size = st.selectbox("Target size", [64, 96, 128], index=0, key="cl_prep_sz")
                proc_img, proc_ms = apply_preprocessing_preview(img_rgb, op_map[op_label], size=r_size)
                ic1, ic2 = st.columns(2, gap="medium")
                with ic1:
                    st.image(img_rgb, caption=f"Original ({img_rgb.shape[1]}×{img_rgb.shape[0]})", width="stretch")
                with ic2:
                    st.image(proc_img, caption=f"Processed ({proc_img.shape[1]}×{proc_img.shape[0]}) · {proc_ms:.2f} ms", width="stretch")

                # Simple grayscale intensity histogram comparison
                from src.preprocessing import calculate_histogram
                import cv2

                h_orig = calculate_histogram(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY))
                h_proc = calculate_histogram(cv2.cvtColor(proc_img, cv2.COLOR_RGB2GRAY))
                fig_h = go.Figure()
                fig_h.add_trace(go.Scatter(y=h_orig / max(h_orig.sum(), 1), name="Original", line=dict(color=COLORS["navy"], width=1.8)))
                fig_h.add_trace(go.Scatter(y=h_proc / max(h_proc.sum(), 1), name="Processed", line=dict(color=COLORS["primary"], width=1.8)))
                fig_h.update_xaxes(title="Grayscale Intensity (0–255)")
                fig_h.update_yaxes(title="Normalized Frequency")
                apply_plotly_theme(fig_h, height=230, horizontal_legend=True)
                st.plotly_chart(fig_h, width="stretch", config={"displayModeBar": False})

            with tab_feat:
                viz_choice = st.radio(
                    "Visualization",
                    ["Colour Histograms", "Uniform LBP", "HOG Gradients", "SIFT Keypoints & BoVW"],
                    horizontal=True,
                    key="cl_viz_choice",
                )
                try:
                    if viz_choice == "Colour Histograms":
                        v = compute_feature_visualizations(img_rgb, "colour")
                        fig_c = go.Figure()
                        fig_c.add_trace(go.Scatter(y=v["hist_r"], name="Red", line=dict(color="#DC2626", width=2)))
                        fig_c.add_trace(go.Scatter(y=v["hist_g"], name="Green", line=dict(color="#059669", width=2)))
                        fig_c.add_trace(go.Scatter(y=v["hist_b"], name="Blue", line=dict(color="#2563EB", width=2)))
                        fig_c.add_trace(go.Scatter(y=v["hist_h"], name="Hue (HSV)", line=dict(color=COLORS["amber"], width=2, dash="dot")))
                        fig_c.update_xaxes(title="16-Bin Histogram Index")
                        fig_c.update_yaxes(title="Normalized Proportion")
                        apply_plotly_theme(fig_c, height=260, horizontal_legend=True)
                        st.plotly_chart(fig_c, width="stretch", config={"displayModeBar": False})

                    elif viz_choice == "Uniform LBP":
                        v = compute_feature_visualizations(img_rgb, "lbp")
                        vc1, vc2 = st.columns([1.0, 1.3], gap="medium")
                        with vc1:
                            st.image(v["lbp_rgb"], caption="Uniform LBP Map (64×64)", width="stretch")
                        with vc2:
                            fig_l = go.Figure(go.Bar(y=v["hist"], marker_color=COLORS["primary"]))
                            fig_l.update_xaxes(title="Uniform LBP Pattern Bin (0–9)")
                            fig_l.update_yaxes(title="Proportion")
                            apply_plotly_theme(fig_l, height=250)
                            st.plotly_chart(fig_l, width="stretch", config={"displayModeBar": False})

                    elif viz_choice == "HOG Gradients":
                        v = compute_feature_visualizations(img_rgb, "hog")
                        vc1, vc2 = st.columns(2, gap="medium")
                        with vc1:
                            st.image(v["preprocessed"], caption="M1 Preprocessed Input (64×64)", width="stretch")
                        with vc2:
                            st.image(v["hog_rgb"], caption="HOG Cell Gradient Orientations", width="stretch")

                    else:
                        v = compute_feature_visualizations(img_rgb, "sift")
                        vc1, vc2 = st.columns([1.0, 1.3], gap="medium")
                        with vc1:
                            st.image(
                                v["keypoint_rgb"],
                                caption=f"SIFT Keypoints ({v['num_keypoints']} detected)",
                                width="stretch",
                            )
                        with vc2:
                            fig_b = go.Figure(go.Bar(y=v["hist"], marker_color=COLORS["navy"]))
                            fig_b.update_xaxes(title="Visual Word Index (0–99)")
                            fig_b.update_yaxes(title="L1-Normalized Frequency")
                            apply_plotly_theme(fig_b, height=250)
                            st.plotly_chart(fig_b, width="stretch", config={"displayModeBar": False})
                            st.caption(f"Active visual words: **{v['non_zero_words']} / {len(v['hist'])}**")
                except Exception as exc:
                    st.error(f"Visualization error: {exc}")
    else:
        render_notice(
            "Upload a pet image to begin",
            "Supports JPG, JPEG, and PNG images (RGB, grayscale, or RGBA). Your upload is preserved across all pages.",
            tone="navy",
        )

    render_footer()
