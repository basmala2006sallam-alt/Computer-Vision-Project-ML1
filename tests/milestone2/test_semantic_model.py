
import torch
import torch.nn as nn

from src.milestone2.semantic_model import (
    build_semantic_model,
    count_semantic_parameters,
    count_component_parameters,
    set_frozen_encoder_eval
)

from src.milestone2.semantic_dataset import (
    get_semantic_dataloader
)

from src.milestone2.train import set_seed


# ============================================================
# 1. Main test
# ============================================================

def main():

    set_seed(42)

    print("\n========================================")
    print("SEMANTIC MODEL VERIFICATION")
    print("========================================")

    # --------------------------------------------------------
    # Select GPU
    # --------------------------------------------------------

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA GPU is not available."
        )

    device = torch.device("cuda")

    print("Device:", device)

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

    # --------------------------------------------------------
    # Build model
    # --------------------------------------------------------

    model = build_semantic_model(

        pretrained=True,

        freeze_encoder=False
    )

    model = model.to(device)

    print("\nU-Net ResNet34 loaded: PASS")

    # --------------------------------------------------------
    # Verify model parameters
    # --------------------------------------------------------

    counts = count_semantic_parameters(
        model
    )

    print("\n========== MODEL PARAMETERS ==========")

    print("Total:", counts["total"])

    print("Trainable:", counts["trainable"])

    print("Frozen:", counts["frozen"])

    print(
        "Trainable percentage:",
        counts["trainable_percentage"]
    )

    assert counts["total"] == counts["trainable"]

    assert counts["frozen"] == 0

    # --------------------------------------------------------
    # Component parameters
    # --------------------------------------------------------

    components = count_component_parameters(
        model
    )

    print("\n========== MODEL COMPONENTS ==========")

    for name, values in components.items():

        print(
            name,
            "| Total:", values["total"],
            "| Trainable:", values["trainable"]
        )

    assert sum(

        values["total"]

        for values in components.values()

    ) == counts["total"]

    print("Parameter verification: PASS")

    # --------------------------------------------------------
    # Load a real training batch
    # --------------------------------------------------------

    loader = get_semantic_dataloader(

        split="train",

        batch_size=2,

        num_workers=0,

        seed=42
    )

    images, masks = next(iter(loader))

    images = images.to(device)

    masks = masks.to(device)

    print("\n========== INPUT VERIFICATION ==========")

    print("Images:", images.shape)

    print("Masks:", masks.shape)

    assert images.shape == (2, 3, 256, 256)

    assert masks.shape == (2, 256, 256)

    assert masks.dtype == torch.int64

    print("Input verification: PASS")

    # --------------------------------------------------------
    # Forward pass
    # --------------------------------------------------------

    model.eval()

    with torch.inference_mode():

        logits = model(images)

    print("\n========== FORWARD PASS ==========")

    print("Output logits:", logits.shape)

    assert logits.shape == (2, 3, 256, 256)

    assert torch.isfinite(logits).all()

    print("Forward pass: PASS")

    # --------------------------------------------------------
    # Generate predicted segmentation masks
    # --------------------------------------------------------

    predictions = logits.argmax(dim=1)

    print(
        "Predicted masks:",
        predictions.shape
    )

    print(
        "Predicted labels:",
        torch.unique(predictions)
    )

    assert predictions.shape == (2, 256, 256)

    assert predictions.min().item() >= 0

    assert predictions.max().item() < 3

    print("Prediction verification: PASS")

    del logits
    del predictions

    # --------------------------------------------------------
    # Test actual training step with mixed precision
    # --------------------------------------------------------

    model.train()

    set_frozen_encoder_eval(model)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(

        model.parameters(),

        lr=1e-4,

        weight_decay=1e-4
    )

    scaler = torch.amp.GradScaler(

        "cuda",

        enabled=True
    )

    # Save one trainable head parameter
    # before the optimizer step.

    parameter = next(

        model.segmentation_head.parameters()
    )

    before = parameter.detach().clone()

    torch.cuda.reset_peak_memory_stats()

    optimizer.zero_grad(set_to_none=True)

    with torch.autocast(

        device_type="cuda",

        dtype=torch.float16
    ):

        logits = model(images)

        loss = criterion(logits, masks)

    assert torch.isfinite(loss).item()

    scaler.scale(loss).backward()

    scaler.step(optimizer)

    scaler.update()

    torch.cuda.synchronize()

    print("\n========== TRAINING STEP ==========")

    print("Cross Entropy Loss:", loss.item())

    assert not torch.equal(

        before,

        parameter.detach()
    ), "Segmentation head weights did not update."

    print("Loss verification: PASS")

    print("Backward pass: PASS")

    print("Weight update verification: PASS")

    # --------------------------------------------------------
    # GPU memory usage
    # --------------------------------------------------------

    allocated = (

        torch.cuda.max_memory_allocated()

        / 1024**2
    )

    reserved = (

        torch.cuda.max_memory_reserved()

        / 1024**2
    )

    print("\n========== GPU MEMORY ==========")

    print(
        f"Peak allocated: {allocated:.2f} MiB"
    )

    print(
        f"Peak reserved: {reserved:.2f} MiB"
    )

    print("\n========================================")

    print("ALL SEMANTIC MODEL TESTS PASSED")

    print("========================================")


if __name__ == "__main__":

    main()
