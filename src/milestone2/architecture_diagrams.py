
from pathlib import Path

import torch
import torch.nn as nn
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch

from torchvision.models import vit_b_16

from src.milestone2.datasets import PROJECT_ROOT
from src.milestone2.experiments import MODEL_BUILDERS


# ============================================================
# 1. Settings
# ============================================================

TRAINING_ROOT = (
    PROJECT_ROOT
    / "results"
    / "milestone2"
    / "classification"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "milestone2"
    / "classification_final"
    / "architecture_diagrams"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

SELECTED_RUNS = [
    ("efficientnet_b0", "efficientnet_b0_trial_04"),
    ("swin_tiny", "swin_tiny_trial_02"),
    ("convnext_tiny", "convnext_tiny_trial_04"),
    ("convnext_tiny", "convnext_tiny_random_30")
]

COLORS = {
    "Frozen": "#DCE8F5",
    "Fine-tuned": "#D8EEDC",
    "New head": "#FFE4AF",
    "Mixed": "#E5DAF3",
    "Operation": "#EEEEEE"
}


# ============================================================
# 2. Parameter counts
# ============================================================

def parameter_counts(module):

    total = sum(
        p.numel()
        for p in module.parameters()
    )

    trainable = sum(
        p.numel()
        for p in module.parameters()
        if p.requires_grad
    )

    return total, trainable


def get_status(module):

    total, trainable = parameter_counts(module)

    if total == 0:
        return "Operation"

    if trainable == 0:
        return "Frozen"

    if trainable == total:
        return "Fine-tuned"

    return "Mixed"


# ============================================================
# 3. Extract actual layer output dimensions
# ============================================================

def inspect_architecture(model, stages):

    records = []

    handles = []

    def make_hook(name, custom_status):

        def hook(module, inputs, output):

            total, trainable = parameter_counts(
                module
            )

            records.append({
                "stage": name,
                "input_shape": str(
                    tuple(inputs[0].shape[1:])
                ),
                "output_shape": str(
                    tuple(output.shape[1:])
                ),
                "total_parameters": total,
                "trainable_parameters": trainable,
                "status": (
                    custom_status
                    or get_status(module)
                )
            })

        return hook

    for name, module, status in stages:

        handle = module.register_forward_hook(
            make_hook(name, status)
        )

        handles.append(handle)

    model.eval()

    try:

        with torch.inference_mode():

            image = torch.zeros(
                1, 3, 224, 224
            )

            output = model(image)

    finally:

        for handle in handles:
            handle.remove()

    return records, output


# ============================================================
# 4. Draw architecture diagram
# ============================================================

def draw_diagram(title, records, totals, filename):

    blocks = [
        {
            "stage": "Input RGB image",
            "output_shape": "(3, 224, 224)",
            "total_parameters": 0,
            "status": "Operation"
        }
    ] + records

    count = len(blocks)

    fig, ax = plt.subplots(
        figsize=(10, max(8, count * 1.1 + 2))
    )

    ax.set_xlim(0, 10)
    ax.set_ylim(0, count + 2)

    ax.axis("off")

    fig.patch.set_facecolor("white")

    ax.text(
        5,
        count + 1.65,
        title,
        ha="center",
        fontsize=17,
        fontweight="bold"
    )

    ax.text(
        5,
        count + 1.15,
        (
            f"Total parameters: {totals[0]:,}  |  "
            f"Trainable: {totals[1]:,}  |  "
            f"Frozen: {totals[0] - totals[1]:,}"
        ),
        ha="center",
        fontsize=10
    )

    for i, block in enumerate(blocks):

        y = count - i

        status = block["status"]

        rectangle = FancyBboxPatch(
            (0.7, y - 0.36),
            8.6,
            0.72,
            boxstyle="round,pad=0.03",
            facecolor=COLORS[status],
            edgecolor="#455468",
            linewidth=1.1
        )

        ax.add_patch(rectangle)

        ax.text(
            5,
            y + 0.13,
            block["stage"],
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold"
        )

        ax.text(
            5,
            y - 0.14,
            (
                f"Output: {block['output_shape']}  |  "
                f"Parameters: "
                f"{block['total_parameters']:,}  |  "
                f"{status}"
            ),
            ha="center",
            va="center",
            fontsize=9
        )

        if i < count - 1:

            ax.annotate(
                "",
                xy=(5, y - 0.63),
                xytext=(5, y - 0.38),
                arrowprops={
                    "arrowstyle": "->",
                    "color": "#455468",
                    "linewidth": 1.3
                }
            )

    legend = [
        Patch(
            facecolor=color,
            edgecolor="#455468",
            label=name
        )
        for name, color in COLORS.items()
    ]

    ax.legend(
        handles=legend,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=3,
        fontsize=9,
        frameon=False
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / f"{filename}.png",
        dpi=220,
        bbox_inches="tight"
    )

    fig.savefig(
        OUTPUT_DIR / f"{filename}.svg",
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 5. EfficientNet-B0 stages
# ============================================================

def efficientnet_stages(model):

    names = [
        "Stem convolution",
        "MBConv stage 1",
        "MBConv stage 2",
        "MBConv stage 3",
        "MBConv stage 4",
        "MBConv stage 5",
        "MBConv stage 6",
        "MBConv stage 7",
        "Final convolution"
    ]

    stages = [
        (name, block, None)
        for name, block in zip(
            names, model.features
        )
    ]

    stages.extend([
        (
            "Global average pooling",
            model.avgpool,
            None
        ),
        (
            "Flatten + Dropout + Linear classifier",
            model.classifier,
            "New head"
        )
    ])

    return stages


# ============================================================
# 6. Swin-Tiny stages
# ============================================================

def swin_stages(model):

    names = [
        "Patch embedding",
        "Swin Transformer stage 1",
        "Patch merging 1",
        "Swin Transformer stage 2",
        "Patch merging 2",
        "Swin Transformer stage 3",
        "Patch merging 3",
        "Swin Transformer stage 4"
    ]

    stages = [
        (name, block, None)
        for name, block in zip(
            names, model.features
        )
    ]

    stages.extend([
        ("Layer normalization", model.norm, None),
        ("Permute NHWC to NCHW", model.permute, None),
        ("Global average pooling", model.avgpool, None),
        ("Flatten", model.flatten, None),
        ("Dropout + Linear classifier", model.head, "New head")
    ])

    return stages


# ============================================================
# 7. ConvNeXt-Tiny stages
# ============================================================

def convnext_stages(model):

    names = [
        "Stem convolution",
        "ConvNeXt stage 1",
        "Downsampling 1",
        "ConvNeXt stage 2",
        "Downsampling 2",
        "ConvNeXt stage 3",
        "Downsampling 3",
        "ConvNeXt stage 4"
    ]

    stages = [
        (name, block, None)
        for name, block in zip(
            names, model.features
        )
    ]

    stages.extend([
        ("Global average pooling", model.avgpool, None),
        ("Layer normalization", model.classifier[0], None),
        ("Flatten", model.classifier[1], None),
        ("Dropout", model.classifier[2], None),
        ("Linear classifier", model.classifier[3], "New head")
    ])

    return stages


STAGE_BUILDERS = {
    "efficientnet_b0": efficientnet_stages,
    "swin_tiny": swin_stages,
    "convnext_tiny": convnext_stages
}


# ============================================================
# 8. Generate ML2 architectures
# ============================================================

def generate_ml2_diagram(model_name, run_name):

    config = pd.read_csv(
        TRAINING_ROOT
        / run_name
        / "config.csv"
    ).iloc[0]

    summary = pd.read_csv(
        TRAINING_ROOT
        / run_name
        / "summary.csv"
    ).iloc[0]

    unfreeze = config["unfreeze_stages"]

    if str(unfreeze) != "all":
        unfreeze = int(unfreeze)

    model = MODEL_BUILDERS[model_name](
        num_classes=int(config["num_classes"]),
        unfreeze_stages=unfreeze,
        dropout=float(config["dropout"]),
        pretrained=True
    )

    totals = parameter_counts(model)

    assert totals[0] == int(
        summary["total_parameters"]
    )

    assert totals[1] == int(
        summary["trainable_parameters"]
    )

    stages = STAGE_BUILDERS[model_name](model)

    records, output = inspect_architecture(
        model,
        stages
    )

    assert output.shape == (1, 37)

    records.append({
        "stage": "Argmax - predicted breed",
        "input_shape": "(37,)",
        "output_shape": "1 of 37 classes",
        "total_parameters": 0,
        "trainable_parameters": 0,
        "status": "Operation"
    })

    pd.DataFrame(records).to_csv(
        OUTPUT_DIR / f"{run_name}.csv",
        index=False
    )

    draw_diagram(
        title=run_name,
        records=records,
        totals=totals,
        filename=run_name
    )

    print(f"{run_name}: PASS")

    print("Total parameters:", totals[0])

    print("Trainable parameters:", totals[1])

    print("Output shape:", tuple(output.shape))

    del model


# ============================================================
# 9. Generate ML1 frozen ViT + KNN architecture
# ============================================================

def generate_ml1_diagram():

    model = vit_b_16(weights=None)

    model.heads = nn.Identity()

    model.requires_grad_(False)

    totals = parameter_counts(model)

    stages = [
        (
            "Patch projection - 16 x 16 patches",
            model.conv_proj,
            None
        ),
        (
            "Patch tokens + CLS token + Transformer encoder",
            model.encoder,
            "Frozen"
        ),
        (
            "CLS embedding - original head removed",
            model.heads,
            "Operation"
        )
    ]

    records, output = inspect_architecture(
        model,
        stages
    )

    assert output.shape == (1, 768)

    records.extend([
        {
            "stage": "Feature standardization",
            "input_shape": "(768,)",
            "output_shape": "(768,)",
            "total_parameters": 0,
            "trainable_parameters": 0,
            "status": "Operation"
        },
        {
            "stage": "K-NN classifier - K=9, cosine distance",
            "input_shape": "(768,)",
            "output_shape": "1 of 37 classes",
            "total_parameters": 0,
            "trainable_parameters": 0,
            "status": "Operation"
        }
    ])

    filename = "ml1_vit_b16_knn"

    pd.DataFrame(records).to_csv(
        OUTPUT_DIR / f"{filename}.csv",
        index=False
    )

    draw_diagram(
        title="ML1 - Frozen ViT-B/16 + K-NN",
        records=records,
        totals=totals,
        filename=filename
    )

    print("ML1 ViT-B/16 + KNN: PASS")

    print("Total parameters:", totals[0])

    print("Trainable parameters:", totals[1])

    print("Embedding shape:", tuple(output.shape))

    del model


# ============================================================
# 10. Main
# ============================================================

def main():

    print("\n========== ARCHITECTURE DIAGRAMS ==========")

    torch.set_num_threads(4)

    generate_ml1_diagram()

    for model_name, run_name in SELECTED_RUNS:

        print("\nProcessing:", run_name)

        generate_ml2_diagram(
            model_name,
            run_name
        )

    print("\nPNG figures:", len(list(
        OUTPUT_DIR.glob("*.png")
    )))

    print("SVG figures:", len(list(
        OUTPUT_DIR.glob("*.svg")
    )))

    print("Architecture tables:", len(list(
        OUTPUT_DIR.glob("*.csv")
    )))

    print("\nOutput directory:", OUTPUT_DIR)

    print("\nALL ARCHITECTURE DIAGRAMS GENERATED")


if __name__ == "__main__":

    main()
