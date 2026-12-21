
import pandas as pd
import torch

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch

from src.milestone2.datasets import PROJECT_ROOT

from src.milestone2.semantic_model import (
    build_semantic_model,
    count_semantic_parameters,
    count_component_parameters
)


OUTPUT = (
    PROJECT_ROOT
    / "results"
    / "milestone2"
    / "semantic_segmentation"
    / "semantic_final"
    / "architecture"
)

OUTPUT.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 1. Inspect actual architecture
# ============================================================

def inspect_model():

    model = build_semantic_model(
        pretrained=False,
        freeze_encoder=False
    )

    model.eval()

    counts = count_semantic_parameters(model)

    components = count_component_parameters(model)

    assert counts["total"] == 24436659

    assert counts["trainable"] == counts["total"]

    encoder_shapes = []

    decoder_shapes = []

    head_shapes = []

    handles = []

    def encoder_hook(module, inputs, outputs):

        encoder_shapes.extend([
            tuple(feature.shape[1:])
            for feature in outputs
        ])

    def decoder_hook(module, inputs, output):

        decoder_shapes.append(
            tuple(output.shape[1:])
        )

    def head_hook(module, inputs, output):

        head_shapes.append(
            tuple(output.shape[1:])
        )

    handles.append(
        model.encoder.register_forward_hook(
            encoder_hook
        )
    )

    for block in model.decoder.blocks:

        handles.append(
            block.register_forward_hook(
                decoder_hook
            )
        )

    handles.append(
        model.segmentation_head.register_forward_hook(
            head_hook
        )
    )

    try:

        with torch.inference_mode():

            output = model(
                torch.zeros(1, 3, 256, 256)
            )

    finally:

        for handle in handles:

            handle.remove()

    assert output.shape == (1, 3, 256, 256)

    assert len(encoder_shapes) == 6

    assert len(decoder_shapes) == 5

    assert head_shapes == [(3, 256, 256)]

    # Verify spatial sizes at skip connections.

    for i in range(4):

        assert (
            encoder_shapes[4 - i][1:]
            == decoder_shapes[i][1:]
        )

    return (
        encoder_shapes,
        decoder_shapes,
        head_shapes[0],
        counts,
        components
    )


# ============================================================
# 2. Save architecture tables
# ============================================================

def save_tables(encoder, decoder, head, components):

    names = [

        "Input RGB",

        "Encoder Stem",

        "ResNet Layer 1",

        "ResNet Layer 2",

        "ResNet Layer 3",

        "ResNet Layer 4"
    ]

    rows = []

    for index, (name, shape) in enumerate(
        zip(names, encoder)
    ):

        rows.append({

            "stage": name,

            "channels": shape[0],

            "height": shape[1],

            "width": shape[2],

            "training_status": (
                "Input"
                if index == 0
                else "Pretrained fine-tuned"
            )
        })

    for index, shape in enumerate(decoder):

        rows.append({

            "stage": f"Decoder Block {index + 1}",

            "channels": shape[0],

            "height": shape[1],

            "width": shape[2],

            "training_status": "New trainable layers"
        })

    rows.append({

        "stage": "Segmentation Head",

        "channels": head[0],

        "height": head[1],

        "width": head[2],

        "training_status": "New trainable head"
    })

    pd.DataFrame(rows).to_csv(

        OUTPUT / "semantic_architecture_dimensions.csv",

        index=False
    )

    component_rows = []

    for name, values in components.items():

        component_rows.append({

            "component": name,

            **values,

            "initialization": (
                "ImageNet pretrained"
                if name == "encoder"
                else "New initialization"
            )
        })

    pd.DataFrame(component_rows).to_csv(

        OUTPUT / "semantic_component_parameters.csv",

        index=False
    )

    print("Architecture tables: SAVED")


# ============================================================
# 3. Draw architecture diagram
# ============================================================

def draw_diagram(
    encoder,
    decoder,
    head,
    counts,
    components
):

    fig, ax = plt.subplots(figsize=(12, 11))

    ax.set_xlim(0, 12)

    ax.set_ylim(-1, 9.5)

    ax.axis("off")

    encoder_color = "#DCE8F5"

    decoder_color = "#D8EEDC"

    head_color = "#FFE4AF"

    input_color = "#EEEEEE"

    def draw_block(x, y, title, shape, color):

        block = FancyBboxPatch(

            (x - 2, y - 0.34),

            4,

            0.68,

            boxstyle="round,pad=0.04",

            facecolor=color,

            edgecolor="#455468",

            linewidth=1.2
        )

        ax.add_patch(block)

        ax.text(
            x,
            y + 0.13,
            title,
            ha="center",
            fontsize=10,
            fontweight="bold"
        )

        ax.text(
            x,
            y - 0.14,
            f"{shape[0]} x {shape[1]} x {shape[2]}",
            ha="center",
            fontsize=9
        )

    def arrow(x1, y1, x2, y2, dashed=False):

        ax.annotate(

            "",

            xy=(x2, y2),

            xytext=(x1, y1),

            arrowprops={

                "arrowstyle": "->",

                "color": "#526578",

                "linewidth": 1.4,

                "linestyle": "--" if dashed else "-"
            }
        )

    encoder_names = [

        "RGB Input",

        "ResNet34 Stem",

        "ResNet Layer 1",

        "ResNet Layer 2",

        "ResNet Layer 3",

        "ResNet Layer 4"
    ]

    # Encoder path.

    for i, (name, shape) in enumerate(
        zip(encoder_names, encoder)
    ):

        y = 6 - i

        draw_block(
            3,
            y,
            name,
            shape,
            input_color if i == 0 else encoder_color
        )

        if i < 5:

            arrow(
                3, y - 0.38,
                3, y - 0.62
            )

    # Decoder path.

    for i, shape in enumerate(decoder):

        y = 2 + i

        draw_block(
            9,
            y,
            f"Decoder Block {i + 1}",
            shape,
            decoder_color
        )

        if i < 4:

            arrow(
                9, y + 0.38,
                9, y + 0.62
            )

        # Skip connections.

        if i < 4:

            arrow(
                5.05, y,
                6.95, y,
                dashed=True
            )

    # Bottleneck connection.

    ax.plot(
        [5.05, 9],
        [1, 1],
        color="#526578",
        linewidth=1.4
    )

    arrow(
        9, 1,
        9, 1.62
    )

    # Segmentation head.

    draw_block(
        9,
        7,
        "Segmentation Head",
        head,
        head_color
    )

    arrow(
        9, 6.38,
        9, 6.62
    )

    ax.text(

        9,
        7.65,

        "Argmax -> 256 x 256 class mask",

        ha="center",

        fontsize=10,

        fontweight="bold"
    )

    arrow(
        9, 7.38,
        9, 7.55
    )

    ax.text(

        6,
        9.1,

        "U-Net with ResNet34 Encoder",

        ha="center",

        fontsize=20,

        fontweight="bold"
    )

    ax.text(

        6,
        8.6,

        f"Total parameters: {counts['total']:,} | "
        f"Trainable: {counts['trainable']:,}",

        ha="center",

        fontsize=12
    )

    ax.text(

        3,
        0.3,

        "Encoder parameters: "
        f"{components['encoder']['total']:,}",

        ha="center",

        fontsize=10
    )

    ax.text(

        9,
        0.3,

        "Decoder parameters: "
        f"{components['decoder']['total']:,}\n"
        "Head parameters: "
        f"{components['segmentation_head']['total']:,}",

        ha="center",

        fontsize=10
    )

    ax.legend(

        handles=[

            Patch(
                facecolor=encoder_color,
                label="Pretrained fine-tuned"
            ),

            Patch(
                facecolor=decoder_color,
                label="New trainable decoder"
            ),

            Patch(
                facecolor=head_color,
                label="New segmentation head"
            )
        ],

        loc="lower center",

        ncol=3,

        frameon=False
    )

    fig.savefig(

        OUTPUT / "unet_resnet34_architecture.png",

        dpi=250,

        bbox_inches="tight"
    )

    fig.savefig(

        OUTPUT / "unet_resnet34_architecture.svg",

        bbox_inches="tight"
    )

    plt.close(fig)

    print("Architecture PNG: SAVED")

    print("Architecture SVG: SAVED")


# ============================================================
# 4. Main
# ============================================================

def main():

    torch.set_num_threads(4)

    print("\n========================================")
    print("SEMANTIC ARCHITECTURE GENERATION")
    print("========================================")

    encoder, decoder, head, counts, components = (
        inspect_model()
    )

    print("\nEncoder dimensions:")

    for i, shape in enumerate(encoder):

        print(f"Stage {i}: {shape}")

    print("\nDecoder dimensions:")

    for i, shape in enumerate(decoder):

        print(f"Block {i + 1}: {shape}")

    print("\nSegmentation head:", head)

    print("Total parameters:", counts["total"])

    print("Trainable parameters:", counts["trainable"])

    print("Architecture verification: PASS")

    save_tables(
        encoder,
        decoder,
        head,
        components
    )

    draw_diagram(
        encoder,
        decoder,
        head,
        counts,
        components
    )

    print("\nOutput directory:", OUTPUT)

    print("\nSEMANTIC ARCHITECTURE GENERATED")


if __name__ == "__main__":

    main()
