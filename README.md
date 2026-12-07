# Team 32 · Oxford-IIIT Pet Breed Recognition

CSE482 Computer Vision · Milestone 1

This project classifies images into the 37 breeds of the Oxford-IIIT Pet dataset. It compares handcrafted descriptors, a frozen ImageNet-pretrained Vision Transformer, and SIFT Bag of Visual Words (BoVW) with nearest-neighbor classifiers. It also evaluates feature fusion and minimum-redundancy maximum-relevance (mRMR) feature selection. The [milestone report](report/Team_32_CSE482_Milestone_1.pdf) explains the methods, results, and full-batch KMeans revision.

## Repository structure

| Path | Contents |
| --- | --- |
| `src/` | Dataset indexing, preprocessing, feature extraction, standardization, fusion, and classifiers |
| `splits/` | Fixed sample manifest, split indices, breed distribution, and split metadata |
| `features/{handcrafted,backbone,bovw,all}_final/` | TRAIN, VAL, and TEST matrices, labels, sample lists, feature dictionaries, and extraction metadata |
| `results/` | Preprocessing and vocabulary experiments, VAL selection, final tables, predictions, confusion matrices, figures, selected indices, and computational costs |
| `notebooks/` | Two Jupyter demonstrations and Python modules for experiments and evaluation |
| `tests/` | Pytest unit and regression tests |
| `report/` | Final milestone PDF |
| `data/` | Local Oxford-IIIT Pet images and annotations, excluded from Git |

## Environment

Use 64-bit Python 3.11. The original run used Python 3.11.1 and PyTorch 2.11.0 with Torchvision 0.26.0 on CUDA 12.8. `requirements.txt` pins project dependencies and includes JupyterLab, nbconvert, ipykernel, and pytest. `requirements_migration.txt` records the prior environment snapshot.

From the repository root, create and activate an environment. On Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

On Linux or macOS, use `python3.11 -m venv .venv` and `source .venv/bin/activate`.

If `.venv` is already in use, use a fresh directory named `venv` in both commands. If the Windows launcher cannot locate Python 3.11, invoke your Python 3.11 executable directly with `-m venv`.

For CPU-only use on Windows or Linux, install the matching CPU wheels first:

```shell
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
```

For an NVIDIA GPU on Windows or Linux, the original CUDA 12.8 configuration uses the command below and requires a compatible NVIDIA driver. ViT uses CUDA when PyTorch detects it and falls back to CPU otherwise. On macOS, install the default platform wheels by running the requirements command directly.

```shell
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
```

Then install the project requirements and confirm the active environment:

```shell
python -m pip install -r requirements.txt
python -m pip check
python -c "import cv2, mrmr, torch, torchvision; print(cv2.__version__, torch.__version__, torchvision.__version__, torch.version.cuda, torch.cuda.is_available())"
```

The live ViT demonstration uses the approximately 330 MiB ImageNet checkpoint from the Torch cache. After dataset setup, `python -m src.extract_backbone_dataset --demo` downloads the checkpoint if needed and runs a small inference check. The cached results demonstration uses the versioned experiment artifacts. See the [official PyTorch wheel matrix](https://pytorch.org/get-started/previous-versions/) for platform details.

## Oxford-IIIT Pet setup

Download the images and annotations archives from the [Oxford-IIIT Pet dataset page](https://www.robots.ox.ac.uk/~vgg/data/pets/). Save them at the repository root as `images.tar.gz` and `annotations.tar.gz`, then extract them into `data/`:

```powershell
New-Item -ItemType Directory -Force data
tar -xzf images.tar.gz -C data
tar -xzf annotations.tar.gz -C data
```

On Linux or macOS, use `mkdir -p data` in place of `New-Item`. The resulting paths include `data/images/Abyssinian_1.jpg`, `data/annotations/trainval.txt`, and `data/annotations/test.txt`. Keep the committed `splits/` files with the committed features and results.

The official 3,680-image train/validation pool was divided 80/20 by breed with seed 42. TRAIN has 2,944 images, VAL has 736, and the official TEST split has 3,669. Sample row order follows the versioned manifest. Class IDs are the dataset's one-based IDs.

## Run the tests and demonstrations

From the repository root, with the environment active:

```shell
python -m pytest -q
python -m ipykernel install --sys-prefix --name team32-m1 --display-name "Python (Team 32 Milestone 1)"
jupyter lab
```

Open a notebook, choose **Python (Team 32 Milestone 1)**, then restart the kernel and run all cells.

- `notebooks/milestone_1_demo.ipynb` presents the milestone results and reproduces the selected results table from the saved artifacts. It is the entry point for reviewing the submission.
- `notebooks/project_live_demo.ipynb` demonstrates the feature and classification workflow on sample images. Set up the dataset and the ViT checkpoint for this notebook.

For fresh-kernel execution with copies of the output written to the Git-ignored cache directory:

```shell
python -m nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=team32-m1 --ExecutePreprocessor.timeout=600 --output-dir=.cache/notebook-runs notebooks/milestone_1_demo.ipynb
python -m nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=team32-m1 --ExecutePreprocessor.timeout=600 --output-dir=.cache/notebook-runs notebooks/project_live_demo.ipynb
```

## Reproduction from raw data

The versioned matrices, tables, figures, and predictions are the submitted results. Use the commands below in a separate copy if a full replay is needed. These modules write to `splits/`, `features/`, and `results/` in that copy.

```shell
python -m src.dataset
python -m src.extract_handcrafted_dataset
python -m notebooks.preprocessing_experiments
python -m src.finalize_handcrafted_dataset
python -m src.extract_backbone_dataset
python -m src.extract_bovw_dataset
python -m src.combine_all_features
python -m notebooks.knn_grid_search
python -m notebooks.mrmr_experiments
```

1. Dataset indexing checks the official annotations and writes the fixed stratified splits. The handcrafted baseline feeds the preprocessing study. Final handcrafted extraction uses the VAL-selected 64 × 64 Gaussian preprocessing and saves 2,098 colour, LBP, GLCM, HOG, and pooled HOG columns.
2. ViT-B/16 uses `IMAGENET1K_V1` weights with its classification head removed and saves 768 features. BoVW fits full-batch Lloyd KMeans to a seeded sample capped at 20 SIFT descriptors per TRAIN image and selects 100 words on VAL from 100, 200, and 500 candidates. Its histograms have 100 columns and use L1 normalization on nonempty rows.
3. ALL concatenates Handcrafted, ViT, and BoVW in that order for 2,966 columns. The K-NN grid tests K in {3, 5, 9, 15} with Euclidean and cosine distance on VAL. Scaling and mRMR fit on TRAIN. The 20, 50, and 100 mRMR feature counts are evaluated on VAL, with the selected feature indices and classifiers saved before fixed-settings evaluation.

For a full replay from existing saved artifacts, move the saved evaluation aside **in the separate copy**. The evaluation module skips execution when the completion file is present. The cost module assembles the timing and memory records after evaluation.

```powershell
Move-Item -LiteralPath results/final_evaluation -Destination results/final_evaluation.saved
python -m notebooks.final_test_evaluation
python -m notebooks.computational_cost
```

The dataset split and random seeds are fixed. CPU and GPU kernels, dependency versions, thread counts, and hardware can affect numerical details and timings. The historical values are preserved in the saved evaluation tables, feature configurations, and `results/computational_cost/hardware.json`.

## Main results

| Feature representation | Dimensions | VAL-selected K-NN | VAL accuracy | TEST accuracy |
| --- | ---: | --- | ---: | ---: |
| Handcrafted | 2,098 | K=3, cosine | 14.13% | 8.94% |
| ViT-B/16 | 768 | K=9, cosine | 91.03% | **89.70%** |
| BoVW | 100 | K=15, cosine | 10.60% | 9.05% |
| ALL | 2,966 | K=15, cosine | 84.38% | 82.91% |
| mRMR on ALL | 100 | K=15, cosine | 88.59% | **87.68%** |

ViT classified 3,291 of 3,669 TEST images correctly. The selected mRMR model classified 3,217 correctly and used 96.63% fewer columns than ALL. Tables 1.2–1.4 are in `results/final_evaluation/`. Table 1.5 and the timing breakdowns are in `results/computational_cost/`.

The original TEST evaluation preceded the change from MiniBatchKMeans to full-batch KMeans and the reduction of the descriptor cap. The revised evaluation reused unaffected TEST results and refreshed the affected evaluations using settings fixed on VAL. TEST scores from the revision are therefore results on a previously observed holdout. The report records this chronology.
