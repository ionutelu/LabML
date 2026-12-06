# Lab 4 – bonus boost

The bonus goes to the teams with the best macro-F1. This folder raises that score for two model families, so the
result counts whatever the instructor decides about pretrained models:

| Track | Rule | lab4 reference |
|---|---|---|
| **scratch** | trained from random weights, our own architectures | `I_combined_128_long`: CV 0.839, test 0.874 (5-fold ensemble) |
| **pretrained** | ImageNet-pretrained torchvision backbones, fine-tuned | `X_convnext_tiny_224`: CV 0.961, test 0.972 |

Everything uses the **same fixed splits** as lab4 (`lab4/processed_data/splits.json`: 5-fold CV + 551-image hold-out
test set, seed 42) and reuses `lab4/common.py` (data cache, GPU augmentation, plots) without changing it.

**How every model works, what each choice means and how the models are combined:
[BOOST_EXPLAINED.md](BOOST_EXPLAINED.md).**

## Result

| Submission | Members (chosen by CV) | CV (OOF) macro-F1 | **Test macro-F1** | Test accuracy | Test errors |
|---|---|---|---|---|---|
| lab4, own model | `I_combined_128_long` (5 fold models) | 0.840 | 0.874 | 0.875 | 69 / 551 |
| **boost, scratch** | lab4 model + the 3 new scratch models | 0.895 | **0.916** | 0.915 | 47 / 551 |
| lab4, bonus | `X_convnext_tiny_224` (5 fold models) | 0.961 | 0.972 | 0.973 | 15 / 551 |
| **boost, pretrained** | ConvNeXt-Small + EfficientNetV2-S + ConvNeXt-Base | 0.975 | **0.987** | 0.987 | **7 / 551** |

- **From scratch: +4.2 points on the test set** (0.874 → 0.916), +5.5 points CV.
- **Pretrained: +1.5 points on the test set** (0.972 → 0.987): fewer than half the errors of ConvNeXt-Tiny.
- Which number counts for the bonus depends on the instructor's answer about pretrained models.

## What is new

- **Training recipe:** AdamW, linear warm-up + cosine learning-rate decay, label smoothing 0.1, MixUp / CutMix on half
  of the batches (scratch track), mixed precision. Early stopping on the validation loss, best weights restored.
- **ResFlowerNet** (scratch): our own residual CNN. Stem (2 conv, stride 2) → 4 stages of residual blocks
  (conv-BN-LeakyReLU-conv-BN + shortcut, stride 2 at every new stage) → global average pooling → dropout → linear.
  The last BatchNorm of every block starts at zero, so each block starts as an identity.
- **Larger pretrained backbones:** ConvNeXt-Small, EfficientNetV2-S, ConvNeXt-Base.
- **Test-time augmentation (TTA):** softmax averaged over the image and its horizontal mirror.
- **Ensembles across architectures:** every combination of the model families of a track (the lab4 reference included)
  is scored on the out-of-fold predictions of the 3,119 CV images. The best combination is the submission. **The test
  set plays no part in the choice**; it is only used to report the result.

## Experiments

| exp_id | Track | Model | Input | Params | Disk / model | Time / fold |
|---|---|---|---|---|---|---|
| `S_flowernet_recipe_128` | scratch | lab4 best architecture, new recipe (isolates the effect of the recipe) | 128 px | 1.2 M | 4.8 MB | 2.0 min |
| `S_resflownet_160` | scratch | ResFlowerNet, 64-128-256-384 channels, 1-2-2-2 blocks | 160 px | 7.7 M | 29 MB | 7.8 min |
| `S_resflownet_large_192` | scratch | ResFlowerNet-L, 64-128-256-512 channels, 2-2-3-2 blocks | 192 px | 12.3 M | 47 MB | 16 min |
| `P_convnext_small_224` | pretrained | ConvNeXt-Small, lr 1e-4, batch 32 | 224 px | 49.5 M | 189 MB | 3.6 min |
| `P_effnetv2_s_224` | pretrained | EfficientNetV2-S, lr 3e-4, batch 32 | 224 px | 20.2 M | 78 MB | 2.4 min |
| `P_convnext_base_224` | pretrained | ConvNeXt-Base, lr 8e-5, batch 24 | 224 px | 87.6 M | 334 MB | 5.5 min |

Pretrained models: AdamW, weight decay 0.05 (0.01 for EfficientNet), max 12 epochs, patience 4, 1 warm-up epoch, no
MixUp / CutMix. Scratch models: AdamW lr 2e-3, weight decay 0.05, 100 epochs, patience 25, 3 warm-up epochs.
Times on the RTX 4060 Laptop GPU; whole run: scratch 129 min, pretrained 59 min, test + ensembles 1.5 min.

## Scratch track

| exp_id | CV macro-F1 | CV with TTA | Test (5 fold models) | Test with TTA |
|---|---|---|---|---|
| lab4 `I_combined_128_long` | 0.839 ± 0.016 | – | 0.874 | 0.877 |
| `S_flowernet_recipe_128` | 0.866 ± 0.011 | 0.867 | 0.897 | 0.903 |
| `S_resflownet_160` | 0.870 ± 0.012 | 0.872 | **0.930** | 0.924 |
| `S_resflownet_large_192` | **0.877 ± 0.014** | **0.876** | 0.919 | 0.919 |

Per fold (macro-F1 without TTA):

| Fold | lab4 | `S_flowernet_recipe_128` | `S_resflownet_160` | `S_resflownet_large_192` |
|---|---|---|---|---|
| 0 | 0.829 | 0.855 | 0.882 | **0.882** |
| 1 | 0.865 | 0.887 | 0.886 | **0.901** |
| 2 | 0.819 | 0.860 | 0.854 | **0.868** |
| 3 | 0.842 | 0.863 | 0.864 | 0.863 |
| 4 | 0.843 | 0.867 | 0.864 | **0.869** |

- **The recipe gives most of the gain.** Same architecture, new recipe only: **+2.7 points** CV. All its folds still
  improved until epoch 89–99 of 100.
- **ResFlowerNet adds a little on top.** At 160 px (7.7 M parameters): +0.4 points CV, within the fold noise. The large
  version at 192 px (12.3 M parameters) adds +1.0 points and is ahead of or tied with the other two on every fold. It
  is the best single model trained from scratch on CV: **+3.7 points over lab4**.
- **Cost:** 2 min per fold (FlowerNet, 128 px) → 7.8 min (ResFlowerNet, 160 px) → 16 min (ResFlowerNet-L, 192 px).
  Only 2 of the 15 scratch folds ended by early stopping (folds 3 and 4 of the large model); the others ran the full
  100 epochs.
- **TTA (mirror average) does not help the scratch models:** between −1.1 and +1.0 points per fold, ≈ 0 on average.
  They are trained with random flips, so they already treat an image and its mirror nearly the same.
- **Fold 2 is the hardest fold for every model.** It is not the class balance (all folds are stratified), but the
  photos: fold 2 holds 21 of the 70 images that all 58 lab4 models got wrong (folds 0, 1, 3, 4: 10–13 each).
- **Test is higher than CV** for every model (+3 to +6 points). The test number of a model is the average of its
  5 fold models (an ensemble), the CV number is one model per fold; lab4 showed the same gap (0.839 → 0.874).

## Pretrained track

| exp_id | CV macro-F1 | CV with TTA | Test (5 fold models) | Test with TTA |
|---|---|---|---|---|
| lab4 `X_convnext_tiny_224` | 0.961 ± 0.004 | – | 0.972 | 0.972 |
| `P_convnext_small_224` | **0.970 ± 0.005** | 0.969 | 0.981 | 0.979 |
| `P_effnetv2_s_224` | 0.963 ± 0.006 | 0.960 | **0.987** | 0.986 |
| `P_convnext_base_224` | 0.968 ± 0.003 | 0.969 | 0.980 | 0.982 |

- **ConvNeXt-Small beats ConvNeXt-Tiny on all 5 folds** (+0.9 points CV), with 1.8× the parameters and 2× the time.
- **ConvNeXt-Base is not better than Small** (0.968 vs 0.970) with 1.8× more parameters and 1.5× more time: on
  3,119 images the extra capacity has nothing left to learn.
- **EfficientNetV2-S** is a different architecture family (found by automated architecture search, squeeze-and-
  excitation blocks). It has the lowest CV of the three but the best single test score: on 551 test images one error
  is 0.2 points, so differences below ~1 point between these models are not meaningful.
- **TTA does not help** here either (±0.3 points): the models were trained with flips.
- Most pretrained folds converged after 5–10 epochs; 9 of 15 still had their best epoch at 9–12, so a slightly longer
  schedule might add a little.

## Ensembles

All combinations per track are in [`results/ensembles.csv`](results/ensembles.csv) (15 per track, with OOF and test
macro-F1). The submission is the combination with the **highest OOF macro-F1**:

| Track | Best single model (OOF) | Chosen ensemble (OOF) | Gain on CV | Test of the ensemble |
|---|---|---|---|---|
| scratch | `S_resflownet_large_192`: 0.876 | all 4 scratch models: **0.895** | +1.9 | **0.916** |
| pretrained | `P_convnext_small_224`: 0.969 | Small + EfficientNetV2-S + Base: **0.975** | +0.6 | **0.987** |

- **Ensembling different architectures helps more than making one model bigger.** In the scratch track even the
  weakest model (lab4's) improves the ensemble, because its errors differ from those of the residual networks.
- In the pretrained track ConvNeXt-Tiny is left out: every combination with it scores lower on CV than the chosen one.
- **On the test set, some other choices score higher**: e.g. `S_resflownet_160` alone reaches 0.924 (with TTA, as
  used in the ensembles) vs 0.916 for the chosen scratch ensemble. Picking a model by its test score would be
  overfitting the test set, so the submission stays the CV choice. With 551 images the standard error of the test
  score is about 1.2 points (scratch) and 0.5 points (pretrained), so these differences are within noise.

Remaining test errors: scratch 47 / 551, mostly tulips → roses (7), dandelion → tulips (6), daisy → dandelion (5),
roses → tulips (5). Pretrained 7 / 551, one or two per class, no pattern. Confusion matrices:
[scratch](results/final/scratch/test_cm.png), [pretrained](results/final/pretrained/test_cm.png).

## How to run

```powershell
cd lab4
.\.venv\Scripts\python boost\run_boost.py                          # everything (resumable)
.\.venv\Scripts\python boost\run_boost.py --steps scratch           # one track
.\.venv\Scripts\python boost\run_boost.py --steps test ensemble     # after the training steps
.\.venv\Scripts\python boost\run_boost.py --steps report            # tables, model summaries, analysis (seconds)
.\.venv\Scripts\python boost\run_boost.py --smoke                   # 2-minute check of the code
```

The lab4 reference weights (`lab4/models/I_combined_128_long/`, `lab4/models/X_convnext_tiny_224/`) must exist for the
test and ensemble steps. Fold weights of this folder go to `boost/models/` (git-ignored, ~3.4 GB).

## Output (`boost/results/`, committed)

| Path | Content |
|---|---|
The same files as `lab4/results/` for every experiment, plus the boost-specific test and ensemble outputs:

| Path | Content | lab4 equivalent |
|---|---|---|
| `experiments.csv` | one row per experiment: config, CV / OOF scores, time, params, size on disk, test scores | `results/experiments.csv` |
| `runs/<exp_id>/` | `summary.json`, `history.json`, `curves.png` (loss + macro-F1 per epoch), `confusion_matrix.png` (OOF), `oof_pred.npy`, `oof_prob.npy` (OOF with TTA) | `results/runs/<exp_id>/` |
| `runs/<exp_id>/model_summary.txt` | config + torchinfo (input / output shape and parameters per layer); scratch models also the forward-hook trace of every layer | `results/final/own_model/model_summary.txt` |
| `test/<exp_id>/` | test result of the 5 fold models with and without TTA, per-class report, confusion matrix (also for the two lab4 references) | `results/final/*/` |
| `ensembles.csv` | every combination per track: OOF and test macro-F1 | – |
| `final/<track>/`, `submission.json` | the chosen submission per track: members, metrics, per-class report, confusion matrix | `results/final/own_model/` |
| `analysis/f1_vs_time.png` | CV macro-F1 vs training time, lab4 and boost together | `results/analysis/f1_vs_time.png` |
| `analysis/hardest_images_check.csv` | how many of lab4's hardest images (missed by all / ≥ 75 % of the 58 lab4 models) each model gets right | `results/analysis/hardest_images.json` |
| `configs.json`, `hardware.json` | all experiment settings, the machine | `stage_I_choice.json`, `hardware.json` |
| `logs/` | full log of every run | `results/logs/` |

Note: the OOF probabilities of the boost models include TTA, those of the two lab4 references do not (lab4 did not
save mirrored predictions). For the ensemble choice this makes no difference in practice, since TTA changes the
scores by less than the fold noise.
