"""Page 6 — Model Comparison: concise, scientifically faithful evaluation summary."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from gui.config import COLORS, FINAL_EVAL_DIR, M2_CLS_FINAL_DIR, M2_SEM_FINAL_DIR
from gui.styles import apply_plotly_theme
from gui.utils import (
    load_m1_artifacts,
    load_m2_classification_tables,
    load_m2_instance_tables,
    load_m2_semantic_tables,
    render_footer,
    render_page_header,
)


def _build_unified_classification_df(m1: dict, m2_cls: dict) -> pd.DataFrame:
    rows = []

    # Milestone 1 key representations from table_1_2_feature_sets_final.csv
    t12 = m1.get("table_1_2")
    label_map = {
        "all_handcrafted": "Handcrafted + K-NN",
        "bovw": "BoVW + K-NN",
        "all": "ALL Features + K-NN",
        "backbone": "ViT-B/16 + K-NN",
    }
    if t12 is not None and not t12.empty:
        for fs in ("all_handcrafted", "bovw", "all", "backbone"):
            sub = t12[t12["feature_set"] == fs]
            if not sub.empty:
                r = sub.iloc[0]
                rows.append({
                    "Milestone": "M1",
                    "Model": label_map[fs],
                    "VAL Accuracy (%)": float(r["val_knn_accuracy_percent"]),
                    "TEST Accuracy (%)": float(r["test_knn_accuracy_percent"]),
                    "TEST Macro-F1": float(r["test_knn_macro_f1"]),
                    "Inference Time (ms/img)": float(r["test_knn_prediction_ms_per_image"]),
                    "Timing Scope": "CPU K-NN on cached features",
                })

    # Best mRMR from table_1_4_mrmr_final.csv
    t14 = m1.get("table_1_4")
    if t14 is not None and not t14.empty:
        sel = t14[t14["selected"]] if "selected" in t14.columns and t14["selected"].any() else t14.tail(1)
        r = sel.iloc[0]
        rows.append({
            "Milestone": "M1",
            "Model": f"mRMR-{int(r['selected_feature_count'])} + K-NN",
            "VAL Accuracy (%)": float(r["val_accuracy_percent"]),
            "TEST Accuracy (%)": float(r["test_accuracy_percent"]),
            "TEST Macro-F1": float(r["test_macro_f1"]),
            "Inference Time (ms/img)": float(r["test_prediction_ms_per_image"]),
            "Timing Scope": "CPU K-NN on cached features",
        })

    # Milestone 2 classifiers (prefer complete table so Timing Scope is preserved)
    t21 = m2_cls.get("table_2_1_complete")
    if t21 is None or t21.empty:
        t21 = m2_cls.get("table_2_1_ml2")
    if t21 is not None and not t21.empty:
        for _, r in t21.iterrows():
            model_name = str(r["Model"])
            if model_name.startswith("ML1"):
                continue
            rows.append({
                "Milestone": "M2",
                "Model": model_name,
                "VAL Accuracy (%)": float(r["VAL Accuracy (%)"]),
                "TEST Accuracy (%)": float(r["TEST Accuracy (%)"]),
                "TEST Macro-F1": float(r["TEST Macro-F1"]) if pd.notna(r.get("TEST Macro-F1")) else None,
                "Inference Time (ms/img)": float(r["Inference Time (ms/image)"]) if pd.notna(r.get("Inference Time (ms/image)")) else None,
                "Timing Scope": str(r.get("Timing Scope", "")),
            })

    return pd.DataFrame(rows)




from gui.final_results import (
    render_final_instance_results,
    render_segmentation_comparison,
    render_instance_figures,
)

def render() -> None:
    render_page_header(
        "Model Comparison",
        "All metrics are read directly from saved Milestone 1 and Milestone 2 evaluation files. Validation and test splits remain strictly separated.",
    )

    m1 = load_m1_artifacts()
    m2_cls = load_m2_classification_tables()
    m2_sem = load_m2_semantic_tables()
    m2_ins = load_m2_instance_tables()

    df = _build_unified_classification_df(m1, m2_cls)
    if df.empty:
        st.warning("No saved classification result CSV files were found.")
        render_footer()
        return

    # Milestone 1 vs Milestone 2 summary strip
    m1_df = df[df["Milestone"] == "M1"]
    m2_df = df[df["Milestone"] == "M2"]
    best_m1 = m1_df.loc[m1_df["TEST Accuracy (%)"].idxmax()] if not m1_df.empty else None
    best_m2 = m2_df.loc[m2_df["TEST Accuracy (%)"].idxmax()] if not m2_df.empty else None

    s1, s2, s3 = st.columns(3, gap="medium")
    with s1:
        st.markdown(
            f"""
            <div class="pv-kpi navy">
                <div class="pv-kpi-label">Highest M1 TEST Accuracy</div>
                <div class="pv-kpi-value">{best_m1['TEST Accuracy (%)']:.2f}%</div>
                <div class="pv-kpi-note">{best_m1['Model']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            f"""
            <div class="pv-kpi">
                <div class="pv-kpi-label">Highest M2 TEST Accuracy</div>
                <div class="pv-kpi-value">{best_m2['TEST Accuracy (%)']:.2f}%</div>
                <div class="pv-kpi-note">{best_m2['Model']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s3:
        gain = best_m2["TEST Accuracy (%)"] - best_m1["TEST Accuracy (%)"] if (best_m1 is not None and best_m2 is not None) else 0.0
        st.markdown(
            f"""
            <div class="pv-kpi">
                <div class="pv-kpi-label">Observed TEST Accuracy Gain</div>
                <div class="pv-kpi-value">+{gain:.2f} pp</div>
                <div class="pv-kpi-note">End-to-end fine-tuning vs frozen features</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # Single interactive classification accuracy comparison chart
    st.markdown('<div class="pv-card-title">Classification Accuracy Comparison (VAL vs TEST)</div>', unsafe_allow_html=True)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="VAL Accuracy (%)",
            x=df["Model"],
            y=df["VAL Accuracy (%)"],
            marker_color=COLORS["navy"],
            text=df["VAL Accuracy (%)"].map(lambda v: f"{v:.1f}%"),
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>VAL: %{y:.2f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="TEST Accuracy (%)",
            x=df["Model"],
            y=df["TEST Accuracy (%)"],
            marker_color=COLORS["primary"],
            text=df["TEST Accuracy (%)"].map(lambda v: f"{v:.1f}%"),
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>TEST: %{y:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(barmode="group", bargap=0.26, bargroupgap=0.08)
    fig.update_yaxes(title="Accuracy (%)", range=[0, 109])
    fig.update_xaxes(tickangle=-18)
    apply_plotly_theme(fig, height=370, horizontal_legend=True)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    # Clean comparison table
    st.markdown('<div class="pv-card-title" style="margin-top:0.3rem;">Classification Models Summary Table</div>', unsafe_allow_html=True)
    st.dataframe(
        df,
        width="stretch",
        hide_index=True,
        column_config={
            "VAL Accuracy (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "TEST Accuracy (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "TEST Macro-F1": st.column_config.NumberColumn(format="%.4f"),
            "Inference Time (ms/img)": st.column_config.NumberColumn(format="%.2f"),
        },
    )
    st.caption(
        "Timing note: M1 timings reflect CPU K-NN search on cached features (excluding feature extraction), "
        "whereas M2 timings reflect GPU FP16 autocast forward passes (batch size 16)."
    )

    st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)

    if not m2_df.empty:

        selected_by_val = m2_df.loc[
            m2_df["VAL Accuracy (%)"].idxmax()
        ]

        st.caption(
            "Model selection was based on validation "
            "accuracy. "
            f"Selected model: {selected_by_val['Model']} "
            f"- VAL Accuracy: "
            f"{selected_by_val['VAL Accuracy (%)']:.2f}%."
        )

    # Compact Semantic & Instance Segmentation sections (full-width to prevent column clipping)
    st.markdown('<div class="pv-card-title">Semantic Segmentation · U-Net ResNet34</div>', unsafe_allow_html=True)
    sem_df = m2_sem.get("final_table")
    if sem_df is not None and not sem_df.empty:
        show_cols = [c for c in ["Split", "Mean IoU (%)", "Pet IoU (%)", "Background IoU (%)", "Border IoU (%)", "Pixel Accuracy (%)", "Inference Time (ms/image)"] if c in sem_df.columns]
        st.dataframe(
            sem_df[show_cols],
            width="stretch",
            hide_index=True,
            column_config={
                "Mean IoU (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "Pet IoU (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "Background IoU (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "Border IoU (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "Pixel Accuracy (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "Inference Time (ms/image)": st.column_config.NumberColumn("Inference (ms/img)", format="%.2f"),
            },
        )
        st.caption("Final evaluation completed on official VAL (736) and TEST (3,669) splits.")
    else:
        st.info("Semantic segmentation summary table not found.")

    st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)

    st.markdown('<div class="pv-card-title">Instance Segmentation · Mask R-CNN ResNet50 FPN</div>', unsafe_allow_html=True)
    if not render_final_instance_results():

        st.info(
            "Final instance evaluation results "
            "are unavailable."
        )

    st.divider()

    render_segmentation_comparison()

    render_instance_figures()

    # Optional expandable section with saved repository figures
    with st.expander("Additional Saved Project Figures", expanded=False):
        figs = [
            ("M1 Feature Set Comparison", FINAL_EVAL_DIR / "final_feature_comparison.png"),
            ("M1 mRMR Selection Comparison", FINAL_EVAL_DIR / "final_mrmr_comparison.png"),
            ("M2 Accuracy vs Inference Time", M2_CLS_FINAL_DIR / "figures" / "accuracy_vs_inference_time.png"),
            ("M2 ConvNeXt-Tiny Tuned TEST Confusion Matrix", M2_CLS_FINAL_DIR / "figures" / "confusion_matrices" / "convnext_tiny_random_30_test.png"),
            ("Semantic VAL vs TEST Metrics", M2_SEM_FINAL_DIR / "figures" / "val_vs_test_metrics.png"),
            ("Semantic TEST Pet IoU Distribution", M2_SEM_FINAL_DIR / "figures" / "test_pet_iou_distribution.png"),
        ]
        avail = [(t, p) for t, p in figs if p.is_file()]
        if avail:
            sel_title = st.selectbox("Select saved figure", [t for t, _ in avail], key="cmp_fig_sel")
            sel_path = dict(avail)[sel_title]
            st.image(str(sel_path), caption=sel_title, width="stretch")
        else:
            st.caption("No saved figure PNGs found.")

    render_footer()
