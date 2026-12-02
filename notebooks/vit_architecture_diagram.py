from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


ROOT = Path(__file__).resolve().parent.parent

OUTPUT = ROOT / "results" / "figures"
OUTPUT.mkdir(parents=True, exist_ok=True)

fig, ax = plt.subplots(figsize=(10, 15))

ax.set_xlim(0, 10)
ax.set_ylim(0, 15)
ax.axis("off")


def block(y, title, description, color):

    patch = FancyBboxPatch(
        (1.3, y),
        7.4,
        1.05,
        boxstyle="round,pad=0.12",
        facecolor=color,
        edgecolor="#334155",
        linewidth=1.5
    )

    ax.add_patch(patch)

    ax.text(
        5, y + 0.73,
        title,
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold"
    )

    ax.text(
        5, y + 0.30,
        description,
        ha="center",
        va="center",
        fontsize=10
    )


def arrow(y_start, y_end):

    ax.annotate(
        "",
        xy=(5, y_end),
        xytext=(5, y_start),
        arrowprops=dict(
            arrowstyle="-|>",
            color="#334155",
            lw=1.8
        )
    )


ax.text(
    5, 14.6,
    "ViT-B/16 - Frozen Feature Extractor",
    ha="center",
    fontsize=19,
    fontweight="bold"
)

ax.text(
    5, 14.15,
    "ImageNet-pretrained weights: IMAGENET1K_V1",
    ha="center",
    fontsize=11
)


blocks = [

    (
        12.6,
        "Input RGB Image",
        "Original Oxford-IIIT Pet image",
        "#f1f5f9"
    ),

    (
        11.0,
        "Image Preprocessing",
        "Resize to 224 x 224, tensor conversion, ImageNet normalization",
        "#dbeafe"
    ),

    (
        9.4,
        "Patch Embedding",
        "196 patches of 16 x 16 pixels -> 196 x 768",
        "#dcfce7"
    ),

    (
        7.8,
        "CLS Token + Positional Embedding",
        "Sequence dimensions: 197 x 768",
        "#dcfce7"
    ),

    (
        6.2,
        "Transformer Encoder x 12",
        "12 attention heads, MLP dimension 3072, residual connections",
        "#dcfce7"
    ),

    (
        4.6,
        "Final Layer Normalization",
        "Output sequence: 197 x 768",
        "#dcfce7"
    ),

    (
        3.0,
        "Extract CLS Token",
        "One 768-dimensional vector per image",
        "#dcfce7"
    ),

    (
        1.4,
        "Classification Head Replaced by Identity",
        "Final output: 768 features - no classification layer",
        "#fef3c7"
    )
]


for y, title, description, color in blocks:

    block(y, title, description, color)


for i in range(len(blocks) - 1):

    arrow(
        blocks[i][0] - 0.12,
        blocks[i + 1][0] + 1.17
    )


ax.text(
    5, 0.65,
    "Total parameters: 85,798,656 | Trainable parameters: 0",
    ha="center",
    fontsize=11,
    fontweight="bold"
)

ax.text(
    5, 0.28,
    "Green blocks: frozen pretrained network operations",
    ha="center",
    fontsize=10,
    color="#166534"
)


path = OUTPUT / "vit_architecture.png"

fig.savefig(
    path,
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)

print("ViT architecture diagram saved to:")
print(path)
