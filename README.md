# BraTS 2020 Brain Tumour Segmentation Neural Network

This project implements a 3D convolutional U-Net pipeline for multimodal brain tumour segmentation on the BraTS 2020 dataset using `keras` with the `torch` backend.

## Dataset

This project uses the [BraTS2020 multimodal MRI dataset](https://www.kaggle.com/datasets/awsaf49/brats20-dataset-training-validation?resource=download).

Each case contains:

- `T1`
- `T1ce`
- `T2`
- `FLAIR`
- A manual voxelwise segmentation mask

BraTS labels are:

- `0`: Background
- `1`: Necrotic / non-enhancing tumour core (`NCR/NET`)
- `2`: Peritumoral edema (`ED`)
- `4`: Gadolinium-enhancing tumour (`ET`)

For training, labels are remapped from `{0, 1, 2, 4}` to `{0, 1, 2, 3}` and mapped back to the BraTS convention during export.

## Model

The network is a 3D U-Net with:

- 4 input channels, one per MRI modality
- Two encoder stages
- A bottleneck block
- Two decoder stages with skip connections
- Voxelwise four-class prediction

Architecture diagram:

![3D U-Net architecture](assets/brats_3d_showcase/figures/model_architecture.png)

## Preprocessing

Each modality volume is:

1. Loaded directly from the raw BraTS NIfTI files.
2. Normalised with non-zero z-score normalisation.
3. Resized to a fixed training volume of `96 x 96 x 64`.
4. Stacked into a 4-channel tensor.

Segmentation masks are resized with nearest-neighbour interpolation to preserve discrete labels.

## Training Setup

Showcase run:

- `100` BraTS training cases used in total
- `70` train / `20` validation / `10` held-out internal test
- Target volume: `96 x 96 x 64`
- Base filters: `4`
- Batch size: `1`
- Optimizer: `Adam`
- Learning rate: `1e-3`
- Loss: weighted cross-entropy + soft Dice loss
- Early stopping patience: `8`
- Early stopping minimum epochs: `12`
- Best checkpoint selected by validation Dice

The run stopped automatically at epoch `29`, with the best validation checkpoint at epoch `21`.

## Quantitative Results

### Best validation checkpoint

| Metric | Score |
| --- | ---: |
| Mean Dice (all classes) | `0.7023` |
| Mean IoU (all classes) | `0.5744` |
| Dice, label `1` (`NCR/NET`) | `0.5362` |
| Dice, label `2` (`ED`) | `0.6182` |
| Dice, label `4` (`ET`) | `0.6580` |

Tumour-only mean Dice across labels `1`, `2`, and `4`: `0.6041`

### Held-out test split

| Metric | Score |
| --- | ---: |
| Mean Dice (all classes) | `0.7308` |
| Mean IoU (all classes) | `0.6089` |
| Dice, label `1` (`NCR/NET`) | `0.6981` |
| Dice, label `2` (`ED`) | `0.4989` |
| Dice, label `4` (`ET`) | `0.7299` |

Tumour-only mean Dice across labels `1`, `2`, and `4`: `0.6423`

## Training Curves

Overall training and validation behaviour:

![Training curves](assets/brats_3d_showcase/figures/training_curves.png)

Per-class validation behaviour:

![Validation per-class curves](assets/brats_3d_showcase/figures/validation_per_class_curves.png)

## Qualitative Results

The training script automatically saves side-by-side ground-truth vs prediction images for validation and test cases.

Held-out test examples:

![Test comparison 1](assets/brats_3d_showcase/comparisons/test/test_BraTS20_Training_022_comparison.png)
![Test comparison 2](assets/brats_3d_showcase/comparisons/test/test_BraTS20_Training_027_comparison.png)

Example inference on an unseen BraTS validation case:

![Inference preview](artifacts/brats_3d_showcase_best_prediction_preview.png)

## Reproducibility

The code expects the dataset to be placed inside:

```text
data/
  BraTS2020_TrainingData/
    MICCAI_BraTS2020_TrainingData/
  BraTS2020_ValidationData/
    MICCAI_BraTS2020_ValidationData/
```

### Environment

Create and activate a virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Install the required packages:

```bash
pip install keras torch nibabel numpy h5py matplotlib pydot pillow
```

If model diagram export fails, install Graphviz and ensure `dot` is on your `PATH`.

### Train

Minimal smoke test:

```bash
python train.py --num-cases 6 --val-fraction 0.2 --test-fraction 0.2 --target-shape 32 32 32 --base-filters 4 --epochs 3 --batch-size 1 --model-path artifacts/assets_smoke.keras --config-path artifacts/assets_smoke_config.json
```

Showcase run:

```bash
python train.py \
  --num-cases 100 \
  --val-fraction 0.2 \
  --test-fraction 0.1 \
  --target-shape 96 96 64 \
  --base-filters 4 \
  --epochs 50 \
  --batch-size 1 \
  --learning-rate 1e-3 \
  --early-stopping-patience 8 \
  --early-stopping-min-epochs 12 \
  --comparison-count 3 \
  --model-path artifacts/brats_3d_showcase.keras \
  --config-path artifacts/brats_3d_showcase_config.json
```

### Inference

```bash
python inf.py \
  --model-path artifacts/brats_3d_showcase_best.keras \
  --config-path artifacts/brats_3d_showcase_config.json \
  --output-path artifacts/brats_3d_showcase_best_prediction.nii.gz
```

This writes:

- A NIfTI segmentation volume
- A PNG preview with MRI, segmentation mask, and overlay

## Outputs

Each training run creates a fresh run-specific folder under `assets/` containing:

- `figures/model_architecture.png`
- `figures/training_curves.png`
- `figures/validation_per_class_curves.png`
- `metrics/best_val_metrics.json`
- `metrics/test_metrics.json`
- `metrics/history.json`
- `comparisons/val/*.png`
- `comparisons/test/*.png`
- `metadata/model_summary.txt`
- `metadata/run_config_full.json`

## Project Structure

```text
train.py   # training, evaluation, plots, metrics, asset export
inf.py     # model loading, prediction, NIfTI export, preview image export
artifacts/ # saved models and inference outputs
assets/    # report-ready figures and metrics generated by training
data/      # BraTS 2020 dataset
```

## Limitations

- The model is trained on resized full volumes rather than patch-based or ROI-based crops.
- The test split is an internal held-out subset of the BraTS training set, not the official challenge evaluation server.
- The network is intentionally compact to fit local hardware constraints.
- Performance could likely be improved with larger capacity, patch sampling, stronger augmentation, or BraTS-style region losses.

## Future Work

- ROI-aware cropping or patch-based 3D training
- Data augmentation for volumetric MRI
- Region-based BraTS metrics such as whole tumour, tumour core, and enhancing tumour
- Cross-validation across multiple case splits
- Larger models once compute budget allows

## References

BraTS 2020 was accessed here for this project:

1. Kaggle dataset mirror:[BraTS2020 Dataset (Training + Validation)](https://www.kaggle.com/datasets/awsaf49/brats20-dataset-training-validation?resource=download)

2. Menze, B. H., Jakab, A., Bauer, S., Kalpathy-Cramer, J., Farahani, K., Kirby, J., et al. (2015). “The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)”. *IEEE Transactions on Medical Imaging*, 34(10), 1993-2024.[https://doi.org/10.1109/TMI.2014.2377694](https://doi.org/10.1109/TMI.2014.2377694)

3. Bakas, S., Akbari, H., Sotiras, A., Bilello, M., Rozycki, M., Kirby, J. S., et al. (2017). “Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation labels and radiomic features”. *Scientific Data*, 4, 170117.[https://doi.org/10.1038/sdata.2017.117](https://doi.org/10.1038/sdata.2017.117)

4. Bakas, S., Reyes, M., Jakab, A., Bauer, S., Rempfler, M., Crimi, A., et al. (2018). “Identifying the best machine learning algorithms for brain tumour segmentation, progression assessment, and overall survival prediction in the BRATS challenge”. *arXiv*.[https://arxiv.org/abs/1811.02629](https://arxiv.org/abs/1811.02629)
