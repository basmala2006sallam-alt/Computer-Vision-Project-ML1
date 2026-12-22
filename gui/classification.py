"""Page 3 — Deep Learning Classification (Milestone 2)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from gui.config import COLORS, DEEP_CLASSIFIERS
from gui.inference import is_torch_available, run_deep_classification
from gui.styles import apply_plotly_theme
from gui.utils import (
    format_breed_name,
    get_model_recorded_metrics,
    render_footer,
    render_notice,
    render_page_header,
    render_shared_uploader,
)


def render(device_str: str) -> None:
    render_page_header(
        "Deep Learning Classification",
        "Fine-tuned Milestone 2 classifiers evaluated with exact validation/test preprocessing (224×224 ImageNet normalization), model.eval(), and torch.inference_mode().",
    )

    torch_ok = is_torch_available()
    pil_img, img_name, img_hash = render_shared_uploader("dl")

    model_keys = list(DEEP_CLASSIFIERS.keys())
    c1, c2 = st.columns([2.2, 1.0], gap="medium")
    with c1:
        selected_key = st.selectbox(
            "Select trained model",
            model_keys,
            format_func=lambda k: (
                f"{DEEP_CLASSIFIERS[k].display_name}  "
                f"({'Ready' if DEEP_CLASSIFIERS[k].checkpoint_path.is_file() else 'Checkpoint missing'})"
            ),
            key="dl_model_key",
        )
    spec = DEEP_CLASSIFIERS[selected_key]
    ckpt_ok = spec.checkpoint_path.is_file()
    can_infer = pil_img is not None and ckpt_ok and torch_ok

    with c2:
        st.markdown("<div style='height:1.55rem;'></div>", unsafe_allow_html=True)
        predict_clicked = st.button(
            "Predict Breed",
            type="primary",
            width="stretch",
            disabled=not can_infer,
            key="dl_predict_btn",
        )

    # Clear notice when checkpoint or PyTorch is unavailable — never substitute ImageNet weights
    if not ckpt_ok:
        render_notice(
            f"Trained checkpoint missing for {spec.display_name}",
            f"Place the trained weights at `{spec.relative_checkpoint_path}`. "
            "No random or generic ImageNet weights are ever substituted for missing pet classification checkpoints.",
            tone="amber",
        )
    elif not torch_ok:
        render_notice(
            "PyTorch is not installed",
            "Install PyTorch and Torchvision (see `GUI_SETUP.md`) to run live deep learning inference.",
            tone="amber",
        )

    rec = get_model_recorded_metrics(spec.run_name)

    run_sig = (img_hash, selected_key, device_str)
    if predict_clicked and can_infer and pil_img is not None:
        with st.spinner(f"Running {spec.display_name} inference..."):
            try:
                res = run_deep_classification(pil_img, model_key=selected_key, device_str=device_str, top_k=3)
                st.session_state["dl_last_result"] = {"sig": run_sig, "data": res}
            except Exception as exc:
                st.error(f"Deep learning inference failed: {exc}")

    # Side-by-side image preview & result / reference accuracy
    left_col, right_col = st.columns([1.0, 1.25], gap="large", vertical_alignment="top")
    with left_col:
        if pil_img is not None:
            st.image(pil_img, caption=f"Input Image · {img_name}", width="stretch")
        else:
            render_notice(
                "No image uploaded",
                "Upload a cat or dog photo above to preview it and run breed classification when the checkpoint is available.",
                tone="navy",
            )

    with right_col:
        cached = st.session_state.get("dl_last_result")
        if cached and cached["sig"] == run_sig:
            res = cached["data"]
            breed_lbl = format_breed_name(res["predicted_breed"])
            sp_tone = "teal" if res["species"] == "Cat" else "navy"
            st.markdown(
                f"""
                <div class="pv-result-card">
                    <div class="pv-result-label">Prediction · {res['display_name']}</div>
                    <div class="pv-result-breed">{breed_lbl}</div>
                    <div style="display:flex;flex-wrap:wrap;gap:0.45rem;align-items:center;">
                        <span class="pv-pill {sp_tone}">Species: {res['species']}</span>
                        <span class="pv-pill teal">Softmax Prob: {res['confidence'] * 100:.2f}%</span>
                    </div>
                    <div class="pv-result-meta">
                        <span>Inference: <strong>{res['inference_ms']:.1f} ms</strong></span>
                        <span>Device: <strong>{res['device'].upper()}</strong></span>
                        <span>Parameters: <strong>{res['params'] / 1e6:.2f}M</strong></span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Top-3 horizontal probability bars
            top_df = pd.DataFrame([
                {
                    "Breed": format_breed_name(p["breed"]),
                    "Probability (%)": p["probability"] * 100.0,
                    "Species": p["species"],
                }
                for p in res["top_k"]
            ])
            fig = go.Figure(
                go.Bar(
                    x=top_df["Probability (%)"],
                    y=top_df["Breed"],
                    orientation="h",
                    marker_color=[COLORS["primary"], COLORS["navy"], "#64748B"][: len(top_df)],
                    text=top_df["Probability (%)"].map(lambda v: f"{v:.2f}%"),
                    textposition="outside",
                    hovertemplate="<b>%{y}</b><br>Softmax probability: %{x:.2f}%<extra></extra>",
                )
            )
            fig.update_yaxes(autorange="reversed", title=None)
            fig.update_xaxes(title="Top-3 Softmax Probability (%)", range=[0, 112])
            apply_plotly_theme(fig, height=215)
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        else:
            st.markdown(
                f"""
                <div class="pv-card">
                    <div class="pv-card-title">{spec.display_name}</div>
                    <p class="pv-card-text">
                        Architecture family: <strong>{spec.family}</strong> · Run ID:
                        <span class="pv-mono">{spec.run_name}</span><br/>
                        Predictions are limited to the 37 pet breeds in the Oxford-IIIT Pet Dataset.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Recorded evaluation benchmark clearly separated from single-image softmax probability
        if rec is not None:
            test_acc = f"{rec['test_acc']:.2f}%" if rec["test_acc"] is not None else "N/A"
            val_acc = f"{rec['val_acc']:.2f}%" if rec["val_acc"] is not None else "N/A"
            params_str = f"{rec['params'] / 1e6:.2f}M" if rec["params"] is not None else "N/A"
            inf_str = f"{rec['inference_ms']:.2f} ms" if rec["inference_ms"] is not None else "N/A"
            st.markdown(
                f"""
                <div class="pv-card" style="background:{COLORS['bg']};">
                    <div class="pv-card-title" style="font-size:0.86rem;">Recorded Benchmark Accuracy (Dataset Evaluation — not image confidence)</div>
                    <div style="display:flex;flex-wrap:wrap;gap:0.9rem 1.5rem;font-size:0.84rem;color:{COLORS['text']};margin-top:0.35rem;">
                        <span><strong>TEST Accuracy:</strong> {test_acc}</span>
                        <span><strong>VAL Accuracy:</strong> {val_acc}</span>
                        <span><strong>Parameters:</strong> {params_str}</span>
                        <span><strong>Recorded Forward:</strong> {inf_str}/img</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    render_footer()
