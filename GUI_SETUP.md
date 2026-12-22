# PetVision AI — GUI Setup Guide

**University:** Ain Shams University  
**Course:** CSE480 — Machine Vision  
**Team:** Team 32  

## 1. Installation

Keep the original `requirements.txt` intact. From the repository root using Python 3.11:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# Install PyTorch matching your system (CPU-only example):
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# Or CUDA 12.8 (training environment used torch==2.11.0, torchvision==0.26.0):
# python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128

python -m pip install -r requirements.txt
python -m pip install -r requirements_gui.txt
```

> Without PyTorch / `segmentation-models-pytorch`, the Overview, Model Comparison, and offline Milestone 1 Classical ML (`Handcrafted` and `BoVW`) features remain fully usable.

## 2. Starting the Application

From the repository root:

```powershell
python -m streamlit run app.py
```

Default URL: `http://localhost:8501`.

If Windows reports `WinError 10013` (port excluded by Hyper-V/WinNAT), run on an open port:

```powershell
python -m streamlit run app.py --server.port 9501
```

## 3. Checkpoint Locations

All paths are resolved relative to the repository root in `gui/config.py`:

```text
checkpoints/milestone2/
├── classification/
│   ├── efficientnet_b0_trial_04/best_model.pth
│   ├── swin_tiny_trial_02/best_model.pth
│   ├── convnext_tiny_trial_04/best_model.pth
│   └── convnext_tiny_random_30/best_model.pth
├── semantic_segmentation/
│   └── unet_resnet34_trial_01/best_model.pth
└── instance_segmentation/
    └── <final_run_name>/best_model.pth
```

### Connecting the Final Instance Segmentation Model

Once Mask R-CNN training finishes, connect the checkpoint **without editing any GUI page** using any one option:
1. Save `results/milestone2/instance_segmentation/trial_comparison/best_instance_configuration.csv` (with column `run_name`) and place its weights at `checkpoints/milestone2/instance_segmentation/<run_name>/best_model.pth`.
2. Save the checkpoint directly to `checkpoints/milestone2/instance_segmentation/final_best_model.pth`.
3. Open `gui/config.py` and set:
   ```python
   INSTANCE_CHECKPOINT_OVERRIDE = "checkpoints/milestone2/instance_segmentation/<run_name>/best_model.pth"
   ```

## 4. Troubleshooting

- **Checkpoint missing warning:** Verify the exact repository-relative `.pth` path shown in the notice banner. The GUI never substitutes ImageNet or random weights for missing pet checkpoints.
- **ViT-B/16 weights not cached:** Enable the download checkbox inside **Classical ML → Advanced Settings**, or pre-cache via `python -m src.extract_backbone_dataset --demo` (requires `data/`).
- **Instance segmentation shows pending notice:** Expected until the final Mask R-CNN checkpoint is placed using Section 3.
- **Force CPU mode:** Set `$env:PETVISION_DEVICE = "cpu"` before launching Streamlit.
