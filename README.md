# Paper reproducibility code

Code for the experiments of *Architecture Selection and Geometric Evaluation for
Vision-Based Tool-Wear Measurement: Seed Variability and Edge-Deployment Latency*:
binary segmentation of cutting-edge wear in broach tooth images and the derived
geometric wear measurements.

The dataset is not distributed with this repository. Edge-device latency measurements
(NVIDIA Jetson) are not included.

## Installation

Python 3.11 and a CUDA GPU are recommended (CPU works, but slowly).

```bash
pip install -r requirements.txt
```

ImageNet encoder weights are downloaded by `segmentation-models-pytorch` / `timm`
on first use.

## Data

The original data consist of 16-bit grayscale images and binary masks of the same
size, paired by file name. Identifiers must follow `T<tool> (<tooth>)`, e.g. `T1 (01)`,
because the tool is used to build the cross-validation folds:

```
originals/
├── Imagenes/   T1 (01).tiff, T1 (02).tiff, ...
└── Mascaras/   T1 (01).png,  T1 (02).png,  ...
```

Build the aligned 128-pixel crops and the development/test split (130/33 images):

```bash
python -m preprocessing.prepare_dataset --originals originals --output data
```

This writes `data/{train,test}/{Imagenes,Mascaras}`. Training only reads `data/train`;
`data/test` is read only by the final evaluation. See [docs/PROTOCOL.md](docs/PROTOCOL.md)
for the exact procedure.

## Experiments

All commands are run from the repository root. Each run writes `config.json`,
`history.csv` and its checkpoints to `--output`; existing non-empty output
directories are never overwritten. Every run is independent, so they can be
distributed over any job scheduler.

### 1. Architecture comparison (leave-one-tool-out, 140 runs)

Models: `unet_simple`, `resunet_resnet50`, `unetpp_resnet50`, `deeplabv3plus_resnet34`,
`deeplabv3plus_resnet50`, `segformer_b2`, `random_forest_pixel`; folds `T1`-`T4`;
seeds `1000`-`1004`.

```bash
for model in unet_simple resunet_resnet50 unetpp_resnet50 deeplabv3plus_resnet34 \
             deeplabv3plus_resnet50 segformer_b2 random_forest_pixel; do
  for fold in T1 T2 T3 T4; do
    for seed in 1000 1001 1002 1003 1004; do
      python -m training.comparison --data-root data --model $model --fold $fold \
        --seed $seed --output results/comparison/$model/fold_$fold/seed_$seed
    done
  done
done
```

Metrics at threshold 0.5 with the best-IoU checkpoints, and the tool-balanced summary:

```bash
python -m analysis.evaluate --data-root data --results results/comparison \
  --output results/eval_comparison --mode comparison --checkpoint-policy best
python -m analysis.summarize_comparison --runs results/eval_comparison/tables/per_seed.csv \
  --output results/eval_comparison/summary.csv
```

Add `--sweep` to `analysis.evaluate` for the 0-1 decision-threshold sweep.

### 2. Finalist seed study (300 runs)

`segformer_b2` and `deeplabv3plus_resnet34`, trained on T2-T4 and validated on T1 with
seeds `2000`-`2149`, keeping the best threshold-tuned F2 checkpoint:

```bash
python -m training.comparison --data-root data --model segformer_b2 --fold T1 \
  --seed 2000 --output results/seeds/segformer_b2/fold_T1/seed_2000 --checkpoint-policy f2
# ... for both models and every seed in 2000..2149

python -m analysis.evaluate --data-root data --results results/seeds \
  --output results/eval_seeds --mode seeds --checkpoint-policy best_f2
```

### 3. Final model (DeepLabV3+ ResNet-34, 5 fits) and test evaluation

Each fit uses all 130 development images for 30 epochs (the median best-IoU epoch of
the comparison runs; pass `--cv-results results/comparison` to derive it from your own
runs instead):

```bash
for seed in 1000 1001 1002 1003 1004; do
  python -m training.final --data-root data --seed $seed --output results/final/seed_$seed
done
python -m analysis.evaluate_final --data-root data --results results/final \
  --output results/eval_final
```

`analysis.infer` applies a trained checkpoint to a folder of images.

## Repository layout

| Path | Content |
| --- | --- |
| `preprocessing/` | Edge alignment, cropping and train/test split |
| `training/models.py` | The six neural architectures |
| `training/common/` | Data loading and augmentation, loss (`losses.py`), training loop, Random Forest baseline |
| `training/comparison.py` | Leave-one-tool-out runs (comparison and seed study) |
| `training/final.py` | Final fits on all development images |
| `analysis/` | Segmentation, thickness, boundary and contour metrics and their aggregation |
| `docs/PROTOCOL.md` | Training, selection and evaluation settings |

## Reproducibility

The code reproduces the paper's data, partitions, hyperparameters and evaluation
procedure. Numerical results are not bit-identical across GPUs or library versions:
GPU convolutions are not deterministic, and the number of data-loader workers changes
the random augmentation sequence. The paper runs used an NVIDIA H100, FP32 and 6
workers, which is the default here.
