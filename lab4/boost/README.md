# Lab 4 – bonus boost

The bonus goes to the teams with the best macro-F1. This folder tries to raise that score for two model families,
so the result counts whatever the instructor decides about pretrained models:

| Track | Rule | lab4 reference |
|---|---|---|
| **scratch** | trained from random weights, our own architectures | `I_combined_128_long`: CV 0.839, test 0.874 (5-fold ensemble) |
| **pretrained** | ImageNet-pretrained torchvision backbones, fine-tuned | `X_convnext_tiny_224`: CV 0.961, test 0.972 |

Everything uses the **same fixed splits** as lab4 (`lab4/processed_data/splits.json`: 5-fold CV + 551-image hold-out
test set, seed 42) and reuses `lab4/common.py` (data cache, GPU augmentation, plots) without changing it.

## What is new

- **Training recipe:** AdamW, linear warm-up + cosine learning-rate decay, label smoothing 0.1, MixUp / CutMix on half
  of the batches (scratch track), mixed precision. Early stopping on the validation loss, best weights restored.
- **ResFlowerNet** (scratch): our own residual CNN. Stem (2 conv, stride 2) → 4 stages of residual blocks
  (conv-BN-LeakyReLU-conv-BN + shortcut, stride 2 at every new stage) → global average pooling → dropout → linear.
  The last BatchNorm of every block starts at zero, so each block starts as an identity.
- **Larger pretrained backbones:** ConvNeXt-Small, EfficientNetV2-S, ConvNeXt-Base.
- **Test-time augmentation (TTA):** softmax averaged over the image and its horizontal mirror.
- **Ensembles across architectures:** every combination of the model families of a track (the lab4 reference included)
  is scored on the out-of-fold predictions of the 3,119 CV images. The best combination is the submission, and only
  then is it evaluated on the test set, so the test set plays no part in the choice.

## Experiments

| exp_id | Track | Model | Input | Params |
|---|---|---|---|---|
| `S_flowernet_recipe_128` | scratch | lab4 best architecture, new recipe (isolates the effect of the recipe) | 128 px | 1.2 M |
| `S_resflownet_160` | scratch | ResFlowerNet, 64-128-256-384 channels, 1-2-2-2 blocks | 160 px | 7.7 M |
| `S_resflownet_large_192` | scratch | ResFlowerNet-L, 64-128-256-512 channels, 2-2-3-2 blocks | 192 px | 12.3 M |
| `P_convnext_small_224` | pretrained | ConvNeXt-Small | 224 px | 50 M |
| `P_effnetv2_s_224` | pretrained | EfficientNetV2-S | 224 px | 21 M |
| `P_convnext_base_224` | pretrained | ConvNeXt-Base | 224 px | 88 M |

## Results so far

| exp_id | CV macro-F1 | CV with TTA | Same folds in lab4 |
|---|---|---|---|
| `S_flowernet_recipe_128` | 0.866 ± 0.011 | 0.867 | 0.839 (`I_combined_128_long`) |
| `S_resflownet_160` | **0.870 ± 0.012** | **0.872** | 0.839 |

- Same architecture, new recipe only: **+2.7 points**. All folds still improved until epoch 89–99 of 100.
- ResFlowerNet (residual blocks + global average pooling, 160 px) adds only **+0.4 points** on top of that, which is
  within the fold noise (it was ahead on folds 0–1, tied on folds 2–4). It is 6× larger (7.7 M parameters, 29 MB) and
  4× slower (7.8 min per fold vs 2 min).

The other experiments, the test-set results and the chosen ensembles follow when the run is finished.

## How to run

```powershell
cd lab4
.\.venv\Scripts\python boost\run_boost.py                          # everything (resumable)
.\.venv\Scripts\python boost\run_boost.py --steps scratch           # one track
.\.venv\Scripts\python boost\run_boost.py --steps test ensemble     # after the training steps
.\.venv\Scripts\python boost\run_boost.py --smoke                   # 2-minute check of the code
```

The lab4 reference weights (`lab4/models/I_combined_128_long/`, `lab4/models/X_convnext_tiny_224/`) must exist for the
test and ensemble steps. Fold weights of this folder go to `boost/models/` (git-ignored).

## Output (`boost/results/`, committed)

| Path | Content |
|---|---|
| `runs/<exp_id>/` | `summary.json`, `history.json`, `curves.png` (loss + macro-F1 per epoch), `confusion_matrix.png`, `oof_prob.npy` (OOF probabilities with TTA), `model_summary.txt` (scratch: layer shapes) |
| `test/<exp_id>/` | test-set result of the 5 fold models, with and without TTA |
| `ensembles.csv` | every combination per track: OOF and test macro-F1 |
| `final/<track>/`, `submission.json` | the chosen submission per track |
| `logs/` | full log of every run |
