
"""Final recorded results for PetVision AI."""

import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from gui.config import (
    COLORS,
    M2_INS_FINAL_TABLE,
    M2_INS_BENCHMARK_CSV,
    M2_SEG_COMPARISON_CSV,
    M2_INS_FINAL_DIR,
    M2_SEG_COMPARISON_DIR,
    INSTANCE_BEST_CONFIG_CSV,
    INSTANCE_TRIAL_RESULTS_CSV,
)

from gui.styles import apply_plotly_theme


def read_table(path):

    if not path.is_file():
        return pd.DataFrame()

    try:
        return pd.read_csv(path)

    except (OSError, pd.errors.ParserError,
            pd.errors.EmptyDataError):
        return pd.DataFrame()


def instance_results_available():

    df = read_table(M2_INS_FINAL_TABLE)

    return (
        not df.empty
        and "split" in df.columns
        and {"val", "test"}.issubset(
            set(df["split"].str.lower())
        )
    )


def render_final_instance_results():

    if not instance_results_available():
        return False

    df = read_table(M2_INS_FINAL_TABLE)

    test = df.loc[
        df["split"].str.lower() == "test"
    ].iloc[0]

    selected = read_table(INSTANCE_BEST_CONFIG_CSV)
    trials = read_table(INSTANCE_TRIAL_RESULTS_CSV)

    st.markdown(
        '<div class="pv-card-title">'
        'Final Mask R-CNN Results'
        '</div>',
        unsafe_allow_html=True
    )

    selected_text = (
        f"Selected run: {test['run_name']}"
    )

    if not selected.empty and "trial" in selected:

        trial_number = int(selected.iloc[0]["trial"])

        selected_text = (
            f"Selected Trial {trial_number:02d}"
        )

    st.success(
        f"{len(trials)} training trials recorded. "
        f"{selected_text}. "
        f"Best epoch: {int(test['best_epoch'])}. "
        "Final VAL and TEST evaluation completed."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "TEST Box AP50",
        f"{test['box_ap50']:.2%}"
    )

    c2.metric(
        "TEST Box AP50:95",
        f"{test['box_ap50_95']:.2%}"
    )

    c3.metric(
        "TEST Mask AP50",
        f"{test['mask_ap50']:.2%}"
    )

    c4.metric(
        "TEST Mask AP50:95",
        f"{test['mask_ap50_95']:.2%}"
    )

    columns = {
        "split": "Split",
        "number_of_images": "Images",
        "box_ap50": "Box AP50 (%)",
        "box_ap50_95": "Box AP50:95 (%)",
        "mask_ap50": "Mask AP50 (%)",
        "mask_ap50_95": "Mask AP50:95 (%)",
    }

    display = df[list(columns)].copy()

    for column in [
        "box_ap50",
        "box_ap50_95",
        "mask_ap50",
        "mask_ap50_95"
    ]:

        display[column] = (
            display[column] * 100
        ).round(2)

    display["split"] = (
        display["split"].str.upper()
    )

    display = display.rename(
        columns=columns
    )

    st.dataframe(
        display,
        width="stretch",
        hide_index=True
    )

    st.caption(
        "COCO Average Precision metrics. "
        "The checkpoint was selected using "
        "validation Mask AP50:95, not TEST."
    )

    benchmark = read_table(
        M2_INS_BENCHMARK_CSV
    )

    if not benchmark.empty:

        b = benchmark.iloc[0]

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Inference Pipeline",
            f"{b['mean_inference_pipeline_ms']:.2f} ms"
        )

        c2.metric(
            "Model Size",
            f"{b['checkpoint_size_mib']:.2f} MiB"
        )

        c3.metric(
            "Throughput",
            f"{b['sequential_images_per_second']:.2f} img/s"
        )

        st.caption(
            f"Benchmark: {int(b['benchmark_images'])} "
            f"VAL images, {int(b['warmup_images'])} "
            "warmup images, batch size 1. "
            "Pipeline timing includes model prediction "
            "and mask materialization."
        )

    return True


def render_segmentation_comparison():

    df = read_table(
        M2_SEG_COMPARISON_CSV
    )

    if df.empty:

        st.info(
            "Final segmentation comparison "
            "results are unavailable."
        )

        return

    row = df.iloc[0]

    st.markdown(
        '<div class="pv-card-title">'
        'Semantic vs Instance Segmentation'
        '</div>',
        unsafe_allow_html=True
    )

    st.caption(
        f"Same {int(row['number_of_images']):,} "
        "official TEST images. "
        "Common 256 x 256 binary pet-mask protocol."
    )

    semantic_iou = float(
        row["semantic_dataset_pet_iou"]
    )

    instance_iou = float(
        row["instance_dataset_pet_iou"]
    )

    semantic_time = float(
        row["semantic_pipeline_time_ms"]
    )

    instance_time = float(
        row["instance_pipeline_time_ms"]
    )

    ratio = (
        instance_time / semantic_time
        if semantic_time > 0
        else None
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "U-Net Pet IoU",
        f"{semantic_iou:.2%}"
    )

    c2.metric(
        "Mask R-CNN Pet IoU",
        f"{instance_iou:.2%}"
    )

    c3.metric(
        "Instance / Semantic Latency",
        f"{ratio:.2f}x"
        if ratio is not None
        else "N/A"
    )

    models = [
        "U-Net ResNet34",
        "Mask R-CNN ResNet50 FPN"
    ]

    table = pd.DataFrame({
        "Model": models,

        "Dataset-level Pet IoU (%)": [
            semantic_iou * 100,
            instance_iou * 100
        ],

        "Mean per-image IoU (%)": [
            row["semantic_mean_image_iou"] * 100,
            row["instance_mean_image_iou"] * 100
        ],

        "Pipeline Time (ms)": [
            semantic_time,
            instance_time
        ]
    })

    st.dataframe(
        table.round(4),
        width="stretch",
        hide_index=True
    )

    left, right = st.columns(2)

    with left:

        fig = go.Figure(
            go.Bar(
                x=["U-Net", "Mask R-CNN"],
                y=[semantic_iou * 100,
                   instance_iou * 100],
                marker_color=[
                    COLORS["navy"],
                    COLORS["primary"]
                ],
                text=[
                    f"{semantic_iou:.2%}",
                    f"{instance_iou:.2%}"
                ],
                textposition="outside"
            )
        )

        fig.update_yaxes(
            range=[0, 110],
            title="Pet IoU (%)"
        )

        fig.update_layout(
            title="Segmentation Quality"
        )

        apply_plotly_theme(
            fig,
            height=300,
            horizontal_legend=False
        )

        st.plotly_chart(
            fig,
            width="stretch",
            config={"displayModeBar": False}
        )

    with right:

        fig = go.Figure(
            go.Bar(
                x=["U-Net", "Mask R-CNN"],
                y=[semantic_time, instance_time],
                marker_color=[
                    COLORS["navy"],
                    COLORS["primary"]
                ],
                text=[
                    f"{semantic_time:.2f} ms",
                    f"{instance_time:.2f} ms"
                ],
                textposition="outside"
            )
        )

        fig.update_yaxes(
            title="Pipeline time (ms)",
            range=[
                0,
                max(semantic_time, instance_time)
                * 1.25
            ]
        )

        fig.update_layout(
            title="Computational Cost"
        )

        apply_plotly_theme(
            fig,
            height=300,
            horizontal_legend=False
        )

        st.plotly_chart(
            fig,
            width="stretch",
            config={"displayModeBar": False}
        )

    st.caption(
        "Pipeline timings are recorded comparison "
        "measurements, not isolated forward-pass times."
    )

    st.info(
        f"The dataset-level Pet IoU difference is "
        f"{abs(instance_iou-semantic_iou)*100:.4f} "
        "percentage points. "
        "Mask R-CNN also produces bounding boxes "
        "and separate instance masks."
    )

    with st.expander(
        "Segmentation Comparison Examples",
        expanded=False
    ):

        for filename in [
            "pet_iou_comparison.png",
            "qualitative_comparison.png"
        ]:

            path = (
                M2_SEG_COMPARISON_DIR
                / "figures"
                / filename
            )

            if path.is_file():

                st.image(
                    str(path),
                    width="stretch"
                )


def render_instance_figures():

    figures_dir = (
        M2_INS_FINAL_DIR / "figures"
    )

    figures = {
        "Final VAL vs TEST Metrics":
            "instance_final_val_test.png",

        "Training Loss":
            "instance_training_loss.png",

        "Validation AP Curves":
            "instance_validation_ap.png",

        "All 10 Trials":
            "instance_trial_comparison.png",

        "Training Time":
            "instance_training_time.png",

        "Architecture":
            "instance_architecture.png",

        "Quality vs Training Cost":
            "instance_accuracy_vs_cost.png",

        "All Training Curves":
            "instance_all_training_curves.png",

        "Prediction Examples 1":
            "instance_predictions_1.png",

        "Prediction Examples 2":
            "instance_predictions_2.png",
    }

    available = {
        title: figures_dir / filename
        for title, filename in figures.items()
        if (figures_dir / filename).is_file()
    }

    if not available:
        return

    with st.expander(
        "Instance Segmentation Results & Figures",
        expanded=False
    ):

        choice = st.selectbox(
            "Select saved figure",
            list(available),
            key="instance_final_figure"
        )

        st.image(
            str(available[choice]),
            caption=choice,
            width="stretch"
        )
