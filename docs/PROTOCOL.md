# Experimental protocol

## Data preparation

`preprocessing/prepare_dataset.py` reproduces the dataset used in the paper from the original
acquisitions (1960 x 1712 px, 16-bit TIFF):

1. Each image is read with OpenCV's default colour conversion, which reduces 16-bit values to
   8 bits by keeping the high byte (`value >> 8`).
2. The tooth's lower cutting edge is detected and fitted with a robust line; the image is rotated
   so that the edge is horizontal, and a 128-pixel-high strip is cut across the full width,
   keeping 20 px below the edge (`preprocessing/tooth_alignment.py`, default parameters).
   The mask receives the same rotation (nearest neighbour) and crop.
3. The 163 identifiers are sorted, shuffled with `random.Random(26)` and the first
   `ceil(0.2 * 163) = 33` are assigned to test; the other 130 form the development set.
   The split is global, not stratified by tool.

With the original data this reproduces the paper's crops and partition byte for byte.

## Shared neural training

| Setting | Value |
| --- | --- |
| Input | One grayscale channel, original resolution, padding to a multiple of 32 |
| Normalization | uint8 / 255 (inputs of other types would use a 1-99.5 percentile rescaling) |
| Loss | 0.5 BCE + 0.5 Tversky; FP weight 0.2, FN weight 0.8, gamma 1 |
| Optimizer | AdamW, learning rate 1e-4, weight decay 0.01 |
| Batch size | 2; shuffle training and discard the incomplete final batch |
| Encoder | ImageNet initialization; frozen for 10 epochs, except compact U-Net |
| Unfreezing | Rebuild AdamW at learning rate 5e-5 |
| Training limit | 200 epochs |
| Early stopping | Patience 20, minimum improvement 1e-4, no stopping before epoch 20 |
| Scheduler | ReduceLROnPlateau, factor 0.5, patience 6, minimum LR 1e-7 |
| Gradient clipping | Norm 1 |
| Precision | FP32 |

Padding is excluded from losses and metrics. Augmentation uses horizontal/vertical flips, rotations, brightness/contrast, Gaussian noise and blur. Exact parameters are saved in `config.json` with each run.

SegFormer uses the SMP `mit_b2` encoder with 256 decoder channels. Random Forest uses 200 trees, up to 10,000 sampled pixels per image and one million overall, targeting 50% foreground.

## Checkpoints and evaluation

The architecture comparison retains the best IoU checkpoint at threshold 0.5 and the best threshold-tuned F2 checkpoint. Training control uses tuned F2. The published reconstructed architecture results use the retained IoU weights.

The finalist study retains only the best tuned-F2 checkpoint for each seed. Its published metrics are recomputed at threshold 0.5.

The final DeepLab protocol uses the median retained best-IoU epoch from all
20 DeepLabV3+/ResNet-34 CV runs (four tools × five seeds): **30 epochs**. Selection
replays the original strict improvement rule, including its 1e-4 minimum delta.
Five new models, seeds **1000–1004**, use all 130 development images and retain
epoch 30, with no final validation, checkpoint search or early stopping. The
learning-rate schedule is the per-epoch median of the rates actually used by
the 20 CV runs: 1e-4 for epochs 1–10, then 5e-5 for epochs 11–30. The encoder is
frozen for ten epochs and AdamW is rebuilt on unfreezing. Other training settings
and augmentations are preserved. No test images are required by training.

This transfers an epoch count, not a matched number of optimizer updates.
It is a reproducible choice, not a guarantee that 30 is the optimal duration.
Final evaluation uses fixed threshold 0.5 on the same 33 historical test images
for all five models. Compute each test metric per seed first, then its arithmetic
mean and sample SD (ddof=1) across five values. Report undefined metric counts.
Do not select a seed, checkpoint or threshold from these test results. This is
not an ensemble and seed SD is not a confidence interval or tool variability.

## Partitions and aggregation

T1–T4 denote physical tools. The four validation folds contain 31, 34, 33 and 32 images respectively. Seeds change initialization and augmentation, not the partitions.

Comparison summaries average seeds within each tool, then tools with equal weight. Tool variability and seed variability are reported separately. The 150-seed study uses one fixed 99/31 partition and is not cross-validation.

Geometry uses the reference calibration of `1000 / 160.8837` µm per pixel. Thickness is the vertical span of foreground in each column. Thickness errors include the union of foreground columns; boundary errors use common columns. Undefined metrics are excluded with their valid counts retained. Empty-reference images are treated separately.

## Reproducibility

Each run records its configuration, training history and selected weights; existing run directories are never overwritten.

Hardware, library versions and worker settings can affect numerical results. The paper runs used one NVIDIA H100 GPU, FP32 and `--num-workers 6` (the data-loader worker count changes the random augmentation streams); the runners use 6 workers by default. cuDNN determinism is not enforced. The repository preserves the scientific settings without requiring the original cluster or deployment hardware; it does not guarantee bitwise reproduction of the full training runs.
