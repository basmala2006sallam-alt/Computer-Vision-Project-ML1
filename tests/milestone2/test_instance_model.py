
import argparse
import gc

import numpy as np
import torch

from src.milestone2.instance_dataset import (
    InstanceSegmentationDataset
)

from src.milestone2.instance_model import (
    build_instance_model,
    count_instance_parameters,
    count_instance_components,
    get_backbone_stage_status,
    move_targets_to_device,
    RESOLUTION_CONFIGS
)

from src.milestone2.train import set_seed


# ============================================================
# 1. Expected Mask R-CNN losses
# ============================================================

EXPECTED_LOSSES = {

    "loss_classifier",

    "loss_box_reg",

    "loss_mask",

    "loss_objectness",

    "loss_rpn_box_reg"
}


# ============================================================
# 2. Load real normal and empty targets
# ============================================================

def get_test_samples():

    dataset = InstanceSegmentationDataset(

        "train",

        augment=False,

        image_size=None
    )

    empty_indices = np.flatnonzero(

        dataset.samples["filename"].to_numpy()

        == "saint_bernard_108.jpg"
    )

    assert len(empty_indices) == 1

    empty_index = int(empty_indices[0])

    empty_image, empty_target = dataset[empty_index]

    assert len(empty_target["labels"]) == 0

    for index in range(len(dataset)):

        image, target = dataset[index]

        if len(target["labels"]) == 1:

            normal_image = image

            normal_target = target

            normal_index = index

            break

    else:

        raise RuntimeError(
            "No normal training target found."
        )

    print(

        "Normal sample:",

        dataset.samples.iloc[normal_index]["filename"],

        tuple(normal_image.shape)
    )

    print(

        "Empty sample:",

        dataset.samples.iloc[empty_index]["filename"],

        tuple(empty_image.shape)
    )

    return (

        [normal_image, empty_image],

        [normal_target, empty_target]
    )


# ============================================================
# 3. Verify model parameter settings
# ============================================================

def verify_parameters(model, stages):

    counts = count_instance_parameters(model)

    components = count_instance_components(model)

    statuses = get_backbone_stage_status(model)

    print("\n========== MODEL PARAMETERS ==========")

    for key, value in counts.items():

        print(f"{key}: {value}")

    assert sum(

        item["total"]

        for item in components.values()

    ) == counts["total"]

    assert sum(

        item["trainable"]

        for item in components.values()

    ) == counts["trainable"]

    if stages == 3:

        expected_frozen = {

            "conv1",

            "layer1"
        }

    elif stages == 5:

        expected_frozen = set()

        assert counts["frozen"] == 0

    else:

        raise ValueError("Unexpected test configuration.")

    print("\n========== BACKBONE STAGES ==========")

    for name, information in statuses.items():

        status = information["status"]

        print(name, status)

        if name in expected_frozen:

            assert status == "FROZEN"

        else:

            assert status == "TRAINABLE"

            assert (

                information["trainable"]

                == information["total"]
            )

    print("\n========== MODEL COMPONENTS ==========")

    for name, information in components.items():

        print(

            name,

            "| Total:", information["total"],

            "| Trainable:", information["trainable"],

            "| Frozen:", information["frozen"]
        )

        if name != "resnet50_backbone":

            assert information["frozen"] == 0

    assert (

        model.roi_heads.box_predictor
        .cls_score.out_features == 2
    )

    assert (

        model.roi_heads.box_predictor
        .bbox_pred.out_features == 8
    )

    assert (

        model.roi_heads.mask_predictor
        .mask_fcn_logits.out_channels == 2
    )

    print("Parameter verification: PASS")

    print("Prediction heads verification: PASS")

    print("Backbone freezing verification: PASS")


# ============================================================
# 4. Verify all resolution configurations
# ============================================================

@torch.no_grad()
def verify_resolutions(images, targets):

    print("\n========== RESOLUTION TESTS ==========")

    # CPU is sufficient for testing the image transformation.

    for name, sizes in RESOLUTION_CONFIGS.items():

        min_size, max_size = sizes

        model = build_instance_model(

            pretrained=False,

            trainable_backbone_layers=5,

            min_size=min_size,

            max_size=max_size
        )

        model.eval()

        transformed, transformed_targets = (

            model.transform(

                images,

                targets
            )
        )

        print(

            f"\n{name}: "

            f"min_size={min_size}, max_size={max_size}"
        )

        for index, image in enumerate(images):

            old_h, old_w = image.shape[-2:]

            new_h, new_w = (

                transformed.image_sizes[index]
            )

            expected_scale = min(

                min_size / min(old_h, old_w),

                max_size / max(old_h, old_w)
            )

            assert abs(

                new_h - old_h * expected_scale

            ) <= 1.1

            assert abs(

                new_w - old_w * expected_scale

            ) <= 1.1

            assert max(new_h, new_w) <= max_size

            expected_masks = (

                len(targets[index]["labels"]),

                new_h,

                new_w
            )

            new_target = transformed_targets[index]

            assert new_target["masks"].shape == (

                expected_masks
            )

            scale = torch.tensor([

                new_w / old_w,

                new_h / old_h,

                new_w / old_w,

                new_h / old_h
            ])

            expected_boxes = (

                targets[index]["boxes"] * scale
            )

            assert torch.allclose(

                new_target["boxes"],

                expected_boxes,

                atol=1e-4,

                rtol=1e-6
            )

            print(

                f"Image {index + 1}: "

                f"{old_h}x{old_w} -> "

                f"{new_h}x{new_w}"
            )

        padded_h, padded_w = (

            transformed.tensors.shape[-2:]
        )

        assert padded_h % 32 == 0

        assert padded_w % 32 == 0

        print(

            "Padded batch shape:",

            tuple(transformed.tensors.shape)
        )

        print("Aspect ratio and target resizing: PASS")

        del model

        del transformed

        del transformed_targets

        gc.collect()

    print("\nAll resolution transformations: PASS")


# ============================================================
# 5. Verify actual inference
# ============================================================

@torch.inference_mode()
def verify_inference(model, images, use_amp):

    model.eval()

    with torch.autocast(

        device_type="cuda",

        dtype=torch.float16,

        enabled=use_amp
    ):

        predictions = model(images)

    assert isinstance(predictions, list)

    assert len(predictions) == len(images)

    print("\n========== INFERENCE TEST ==========")

    for index, (image, prediction) in enumerate(

        zip(images, predictions)
    ):

        height, width = image.shape[-2:]

        boxes = prediction["boxes"]

        labels = prediction["labels"]

        scores = prediction["scores"]

        masks = prediction["masks"]

        objects = len(labels)

        assert boxes.shape == (objects, 4)

        assert scores.shape == (objects,)

        assert masks.shape == (

            objects, 1, height, width
        )

        assert torch.isfinite(boxes).all()

        assert torch.isfinite(scores).all()

        assert torch.isfinite(masks).all()

        if objects > 0:

            assert (labels == 1).all()

            assert (scores >= 0).all()

            assert (scores <= 1).all()

            assert (masks >= 0).all()

            assert (masks <= 1).all()

            assert (boxes[:, :2] >= 0).all()

            assert (boxes[:, 2] <= width + 1e-3).all()

            assert (boxes[:, 3] <= height + 1e-3).all()

            assert (

                boxes[:, 2] > boxes[:, 0]

            ).all()

            assert (

                boxes[:, 3] > boxes[:, 1]

            ).all()

        print(

            f"Image {index + 1}: "

            f"{objects} predicted objects"
        )

        print("Boxes:", tuple(boxes.shape))

        print("Masks:", tuple(masks.shape))

    print("Original-resolution inference: PASS")


# ============================================================
# 6. Verify five loss components
# ============================================================

def verify_losses(losses):

    assert set(losses.keys()) == EXPECTED_LOSSES

    for name, loss in losses.items():

        assert loss.ndim == 0

        assert torch.isfinite(loss).item()

        assert loss.item() >= 0

        print(f"{name}: {loss.item():.6f}")

    total_loss = sum(losses.values())

    assert torch.isfinite(total_loss).item()

    print(f"Total loss: {total_loss.item():.6f}")

    return total_loss


# ============================================================
# 7. Actual training step
# ============================================================

def verify_training(
    model,
    images,
    targets,
    stages,
    use_amp
):

    model.train()

    optimizer = torch.optim.AdamW(

        [

            parameter

            for parameter in model.parameters()

            if parameter.requires_grad
        ],

        lr=1e-4,

        weight_decay=1e-4
    )

    scaler = torch.amp.GradScaler(

        "cuda",

        enabled=use_amp,

        init_scale=1024.0
    )

    stem_parameter = (

        model.backbone.body.conv1.weight
    )

    head_parameter = (

        model.roi_heads
        .mask_predictor
        .mask_fcn_logits
        .weight
    )

    stem_before = (

        stem_parameter.detach().clone()
    )

    head_before = (

        head_parameter.detach().clone()
    )

    optimizer.zero_grad(set_to_none=True)

    torch.cuda.reset_peak_memory_stats()

    print("\n========== TRAINING STEP ==========")

    print("Trainable backbone layers:", stages)

    print("Mixed precision:", use_amp)

    print(

        "Objects in each target:",

        [len(t["labels"]) for t in targets]
    )

    with torch.autocast(

        device_type="cuda",

        dtype=torch.float16,

        enabled=use_amp
    ):

        losses = model(images, targets)

        total_loss = verify_losses(losses)

    if use_amp:

        scaler.scale(total_loss).backward()

        scaler.unscale_(optimizer)

    else:

        total_loss.backward()

    assert head_parameter.grad is not None

    assert torch.isfinite(

        head_parameter.grad

    ).all()

    assert head_parameter.grad.abs().sum().item() > 0

    if stages == 3:

        assert stem_parameter.grad is None

    else:

        assert stem_parameter.grad is not None

        assert torch.isfinite(

            stem_parameter.grad

        ).all()

        assert stem_parameter.grad.abs().sum().item() > 0

    # Verify all calculated gradients are finite.

    for name, parameter in model.named_parameters():

        if parameter.grad is not None:

            assert torch.isfinite(

                parameter.grad

            ).all(), f"Non-finite gradient: {name}"

    if use_amp:

        scaler.step(optimizer)

        scaler.update()

    else:

        optimizer.step()

    torch.cuda.synchronize()

    assert not torch.equal(

        head_before,

        head_parameter.detach()
    )

    if stages == 3:

        assert torch.equal(

            stem_before,

            stem_parameter.detach()
        )

        print("Frozen stem weight protection: PASS")

    else:

        assert not torch.equal(

            stem_before,

            stem_parameter.detach()
        )

        print("Full backbone weight update: PASS")

    print("Multi-task loss: PASS")

    print("Backward pass: PASS")

    print("Mask predictor weight update: PASS")

    print(

        f"Peak allocated: "

        f"{torch.cuda.max_memory_allocated() / 1024**2:.2f} MiB"
    )

    print(

        f"Peak reserved: "

        f"{torch.cuda.max_memory_reserved() / 1024**2:.2f} MiB"
    )

    optimizer.zero_grad(set_to_none=True)


# ============================================================
# 8. Verify a completely empty training batch
# ============================================================

def verify_empty_batch(model, image, target, use_amp):

    model.train()

    assert len(target["labels"]) == 0

    model.zero_grad(set_to_none=True)

    print("\n========== EMPTY BATCH TEST ==========")

    with torch.autocast(

        device_type="cuda",

        dtype=torch.float16,

        enabled=use_amp
    ):

        losses = model(

            [image],

            [target]
        )

        total_loss = verify_losses(losses)

    assert abs(losses["loss_mask"].item()) < 1e-6

    assert abs(losses["loss_box_reg"].item()) < 1e-6

    assert abs(losses["loss_rpn_box_reg"].item()) < 1e-6

    total_loss.backward()

    for name, parameter in model.named_parameters():

        if parameter.grad is not None:

            assert torch.isfinite(

                parameter.grad

            ).all(), name

    model.zero_grad(set_to_none=True)

    print("Empty batch forward pass: PASS")

    print("Empty batch backward pass: PASS")

    print("Zero-object regression losses: PASS")


# ============================================================
# 9. Verify checkpoint-compatible architecture
# ============================================================

@torch.no_grad()
def verify_restoration(model, stages):

    restored = build_instance_model(

        pretrained=False,

        trainable_backbone_layers=stages,

        min_size=256,

        max_size=384
    )

    state = model.state_dict()

    restored.load_state_dict(

        state,

        strict=True
    )

    restored_state = restored.state_dict()

    assert set(state) == set(restored_state)

    for key in state:

        assert torch.equal(

            state[key].cpu(),

            restored_state[key]

        ), key

    assert (

        count_instance_parameters(model)

        == count_instance_parameters(restored)
    )

    del restored

    print("Checkpoint-compatible restoration: PASS")


# ============================================================
# 10. GPU cleanup
# ============================================================

def cleanup_gpu():

    gc.collect()

    torch.cuda.empty_cache()


# ============================================================
# 11. Main verification
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--fp32",

        action="store_true"
    )

    args = parser.parse_args()

    use_amp = not args.fp32

    if not torch.cuda.is_available():

        raise RuntimeError("CUDA GPU unavailable.")

    torch.set_num_threads(4)

    set_seed(42)

    device = torch.device("cuda")

    print("\n========================================")

    print("CONFIGURABLE MASK R-CNN VERIFICATION")

    print("========================================")

    print("GPU:", torch.cuda.get_device_name(0))

    print("Mixed precision:", use_amp)

    images_cpu, targets_cpu = get_test_samples()

    # Verify all four resolutions on CPU first.

    verify_resolutions(

        images_cpu,

        targets_cpu
    )

    images = [

        image.to(device)

        for image in images_cpu
    ]

    targets = move_targets_to_device(

        targets_cpu,

        device
    )

    # --------------------------------------------------------
    # Test partial and full fine-tuning independently.
    # --------------------------------------------------------

    for stages in [3, 5]:

        set_seed(42)

        cleanup_gpu()

        print("\n========================================")

        print("TRAINABLE BACKBONE LAYERS:", stages)

        print("========================================")

        model = build_instance_model(

            pretrained=True,

            trainable_backbone_layers=stages,

            min_size=256,

            max_size=384
        )

        model = model.to(device)

        print("COCO-pretrained model loaded: PASS")

        verify_parameters(

            model,

            stages
        )

        verify_inference(

            model,

            images,

            use_amp
        )

        verify_training(

            model,

            images,

            targets,

            stages,

            use_amp
        )

        verify_empty_batch(

            model,

            images[1],

            targets[1],

            use_amp
        )

        verify_restoration(

            model,

            stages
        )

        del model

        cleanup_gpu()

        print(f"\nBackbone configuration {stages}: PASS")

    print("\n========================================")

    print("ALL CONFIGURABLE MASK R-CNN TESTS PASSED")

    print("========================================")


if __name__ == "__main__":

    main()
