
import matplotlib.pyplot as plt
import torch

from src.milestone2.datasets import (
    get_classification_dataloader,
    IMAGENET_MEAN,
    IMAGENET_STD,
    PROJECT_ROOT
)


def main():

    torch.manual_seed(42)

    # Load one training batch
    loader = get_classification_dataloader(
        split="train",
        batch_size=8
    )

    images, labels = next(iter(loader))

    # Map numerical labels to breed names
    samples = loader.dataset.samples

    class_names = (
        samples
        .drop_duplicates("class_id")
        .set_index("class_id")["breed"]
        .to_dict()
    )

    # Reverse ImageNet normalization for visualization
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)

    images = images * std + mean
    images = images.clamp(0, 1)

    # Display the eight images
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))

    for i, ax in enumerate(axes.flat):

        image = images[i].permute(1, 2, 0).numpy()
        label = labels[i].item()

        breed = class_names[label + 1]

        ax.imshow(image)

        ax.set_title(
            f"{breed}\nLabel: {label}",
            fontsize=10
        )

        ax.axis("off")

    fig.suptitle(
        "Milestone 2 - Classification Training Batch",
        fontsize=16
    )

    plt.tight_layout()

    # Save visualization
    output_dir = PROJECT_ROOT / "results" / "milestone2"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "classification_batch.png"

    plt.savefig(output_path, dpi=150)

    print(f"Figure saved to: {output_path}")

    plt.show()


if __name__ == "__main__":
    main()
