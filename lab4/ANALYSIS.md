# Lab 4 — Results and analysis

Analysis of the full experiment run (`python run_all.py`) on the teammate's machine. Setup, data and protocol are
described in [DOCUMENTATION.md](DOCUMENTATION.md); this file covers only **what came out and what it means**.

| | |
|---|---|
| Hardware | Intel Core i9-14900HX (24 threads) + **NVIDIA GeForce RTX 4060 Laptop GPU** (8 GB), Windows 11 |
| Software | Python 3.12.10, PyTorch 2.11.0 + CUDA 12.8, cuDNN 9.19 |
| Experiments | 1 baseline + 54 grid (stages A–H) + 3 combined (stage I) + 1 bonus = **59 experiments × 5 folds** |
| Training time | ≈ 69 min summed over all CV trainings, ≈ 85 min for the whole pipeline (incl. final model, benchmark, bonus) |
| Raw results | [results/experiments.csv](results/experiments.csv), one folder per experiment in [results/runs/](results/runs/) (curves, confusion matrix, summary, OOF predictions) |

All quality numbers are **macro-F1** (mean over the 5 classes). "CV F1" = mean ± std over the 5 validation folds.

---

## 1. Headline results

| Model | CV macro-F1 | Test macro-F1 | Test accuracy | Parameters | Size on disk |
|---|---|---|---|---|---|
| Baseline CNN (3 conv, 64 px) | 0.756 ± 0.016 | – | – | 2.19 M | 8.4 MB |
| **Our best model** (`I_combined_128_long`), retrained on all CV data | **0.839 ± 0.016** | **0.848** | 0.851 | 1.24 M | 4.8 MB |
| Same, ensemble of its 5 fold models | – | **0.874** | 0.875 | 5 × 1.24 M | 5 × 4.8 MB |
| Bonus: ConvNeXt-Tiny, ImageNet-pretrained, fine-tuned at 224 px (ensemble of 5) | **0.961 ± 0.004** | **0.972** | 0.973 | 27.8 M | 106 MB |

- Our own CNN went from **0.756 → 0.839** CV macro-F1 (+8.4 points) over the course of the grid search, and it
  ended up with **fewer** parameters than the baseline.
- The test score (0.848) is in line with the CV score (0.839). Choosing the model on CV did not overfit the test set:
  the hold-out set was used only once, at the end.
- Averaging the 5 fold models adds another **+2.6 points** on the test set (0.848 → 0.874) at no extra training cost,
  because those models already exist from cross-validation.
- The pretrained ConvNeXt is in a different league (0.972). It is reported separately because it is not
  "our" architecture (see §11).
- **After the grid** (§13, `boost/`): a better training recipe, our own residual CNN and ensembles raise the
  from-scratch test macro-F1 to **0.916**, and larger pretrained backbones raise the pretrained one to **0.987**.

---

## 2. How reliable are the differences?

Before reading the stage results: fold-to-fold noise is large compared to many of the effects.

- The std of the CV F1 over folds is typically **0.01–0.03**.
- Since every experiment uses **the same 5 folds**, we can compare an experiment with the baseline fold by fold. The
  std of these paired differences is ≈ 0.01–0.03, so differences **below ≈ 0.015 are not reliable**.
- As an extra check, the table below counts in how many of the 5 folds the experiment beat the baseline. 5/5 or 0/5
  is a clear signal; 2/5 or 3/5 is noise.

Practical consequence: in stages B, C (apart from tanh / sigmoid), E and F most variants are **statistically tied**
with the baseline. The stage "winners" that stage I combined were often chosen by margins of 0.001–0.008.

---

## 3. Effect of each hyperparameter (stages A–H, 64 px)

Δ = CV F1 minus baseline (0.756). Time = mean training time per epoch on the GPU (5-fold run).

### 3.1 Stage A — convolution layers and pooling

| Conv layers | Pooling | CV F1 | Δ | Wins / 5 | Params | Disk | s / epoch |
|---|---|---|---|---|---|---|---|
| 0 (MLP on pixels) | – | 0.556 ± 0.028 | −0.200 | 0 | 3.15 M | 12.0 MB | 0.19 |
| 1 | yes | 0.685 ± 0.019 | −0.071 | 0 | 8.39 M | 32.0 MB | 0.33 |
| 2 | yes | 0.718 ± 0.016 | −0.037 | 0 | 4.22 M | 16.1 MB | 0.31 |
| 3 (baseline) | yes | 0.756 ± 0.016 | – | – | 2.19 M | 8.4 MB | 0.36 |
| 4 | yes | 0.762 ± 0.028 | +0.006 | 4 | 1.44 M | 5.5 MB | 0.33 |
| **5** | yes | **0.776 ± 0.012** | **+0.021** | **5** | 2.03 M | 7.8 MB | 0.44 |
| 6 | yes | 0.767 ± 0.039 | +0.011 | 4 | 2.62 M | 10.0 MB | 0.49 |
| 1 | **no** | 0.667 ± 0.010 | −0.089 | 0 | 33.6 M | 128 MB | 0.71 |
| 2 | **no** | 0.698 ± 0.019 | −0.058 | 0 | 67.1 M | 256 MB | 1.47 |
| 3 | **no** | 0.731 ± 0.017 | −0.024 | 0 | **134.3 M** | **512 MB** | **3.08** |

- **Convolutions are the single most important factor.** The plain MLP on raw pixels reaches only 0.556. A single
  conv layer already adds +13 points. Quality keeps rising up to 5 layers; the 6th layer brings nothing and makes
  training less stable across folds (std 0.039).
- **Pooling wins at every depth** (+2–3 points) and makes the model *much* smaller and faster. Without pooling the
  flattened feature map is huge, so the first dense layer explodes: 3 conv layers without pooling have
  **134 M parameters (512 MB on disk) and train ~9× slower per epoch**, yet score *worse* than the 2.2 M-parameter
  pooled version. The parameters are spent on memorising pixel positions instead of learning translation-invariant
  features.
- Parameter count is **not** a proxy for quality: the best models in this stage are among the smallest. Deeper
  pooled networks end with a small feature map (4 × 4), which keeps the dense layer small.

### 3.2 Stage B — hidden (dense) layers and neurons

| Hidden layers | CV F1 range | Best | Worst |
|---|---|---|---|
| 1 layer (64 / 128 / 256 / 512) | 0.747 – 0.758 | 64 → 0.758 | 512 → 0.747 |
| 2 layers | 0.743 – 0.764 | **64-32 → 0.764** | 512-256 → 0.743 |
| 3 layers | 0.749 – 0.758 | 128-64-32 → 0.758 | 256-128-64 → 0.749 |

- All 11 variants fall within **±0.013** of the baseline, i.e. inside the noise band. The classifier head matters very
  little once the convolutional features are good.
- There is a weak but consistent trend that **narrow heads are as good or slightly better**: 64 or 64-32 neurons
  match 512-256 with **3.5–7× fewer parameters** (0.62 M vs 4.4 M, 2.4 MB vs 17 MB). Wide heads overfit slightly
  more (largest train/val gap: 512-256-128 with 0.13).
- Extra layers cost little time (~0.29 → 0.35–0.45 s / epoch) but slow convergence: 3 narrow layers needed
  ~34 epochs vs ~15 for the baseline.

### 3.3 Stage C — activation function

| Activation | CV F1 | Δ | Wins / 5 | Best epoch (mean) |
|---|---|---|---|---|
| LeakyReLU | **0.759** | +0.003 | 3 | 19.6 |
| ReLU (baseline) | 0.756 | – | – | 15.0 |
| GELU | 0.754 | −0.001 | 2 | 16.4 |
| ELU | 0.749 | −0.007 | 2 | 26.0 |
| Tanh | 0.729 | −0.026 | 1 | 35.4 |
| Sigmoid | 0.638 | **−0.118** | 0 | 17.6 |

- The ReLU family (ReLU, LeakyReLU, GELU, ELU) is tied. LeakyReLU "won" by 0.003, which is noise.
- **Saturating activations are clearly worse.** Tanh converges much more slowly (best epoch 35 vs 15). Sigmoid
  underfits: train and validation F1 stay together at ~0.65 and the curves jump by ±0.1 from epoch to epoch.
  Its outputs are never centred at zero and its gradient is at most 0.25, so learning through 4 stacked layers is
  slow and unstable even with batch normalisation.
- The activation does not change the time per epoch (0.36–0.37 s for all).

### 3.4 Stage D — learning rate (Adam)

| Learning rate | CV F1 | Δ | Wins / 5 | Best epoch |
|---|---|---|---|---|
| 1e-2 | 0.726 | −0.029 | 0 | 16.4 |
| 3e-3 | 0.742 | −0.013 | 2 | 16.6 |
| **1e-3 (baseline)** | **0.756** | – | – | 15.0 |
| 3e-4 | 0.740 | −0.016 | 1 | 17.6 |
| 1e-4 | 0.735 | −0.021 | 2 | 23.2 |

A classic inverted U with the optimum at Adam's default **1e-3**. At 1e-2 the validation curve is noisier and the
model ends at a worse optimum (0/5 folds better). At 1e-4 learning is slower (best epoch 23 instead of 15), and early
stopping ends the run before the model has caught up. The time per epoch is the same; the total time depends only on
how many epochs early stopping allows.

### 3.5 Stage E — L1 and L2 regularisation

| L1 \ L2 | 0 | 1e-4 | 1e-3 |
|---|---|---|---|
| **0** | 0.756 (baseline) | 0.750 | 0.741 |
| **1e-6** | 0.744 | **0.760** | 0.745 |
| **1e-5** | 0.747 | 0.757 | 0.747 |
| **1e-4** | 0.729 | – | – |

- Small amounts of L1 / L2 are **neutral**: everything between 0.741 and 0.760 is within noise. The "winner"
  (L1 1e-6 + L2 1e-4) is only +0.004.
- **Strong L1 (1e-4) hurts** (−0.026, 0/5 folds better). It pushes many weights to exactly zero and the model
  underfits: its train F1 is the lowest in the stage (0.79) and its train/val gap is the smallest (0.065).
- L1 / L2 add almost no compute (0.31 s / epoch for all), and they don't change the model size (pruned-to-zero
  weights are still stored as float32).
- Why so little effect: the network is already strongly regularised by augmentation, BatchNorm, dropout and early
  stopping. Weight penalties are the weakest of these tools.

### 3.6 Stage F — dropout × batch normalisation

| Dropout | 0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | mean |
|---|---|---|---|---|---|---|---|
| **with BN** | 0.740 | 0.757 | 0.743 | 0.756 | 0.741 | **0.758** | **0.749** |
| **without BN** | 0.716 | 0.730 | 0.737 | 0.739 | 0.744 | 0.743 | 0.735 |

- **Batch normalisation helps** by +1.4 points on average, and it wins at 5 of the 6 dropout values. It costs
  ~15 % more time per epoch (0.30 vs 0.26 s).
- **Without BN, dropout clearly helps**: F1 rises monotonically from 0.716 (no dropout, largest train/val gap 0.13)
  to ~0.744 at 0.4–0.5.
- **With BN, dropout has no clear trend** (0.740–0.758, zig-zag). BN already regularises (each batch is normalised
  with noisy batch statistics), so dropout on top adds little. No dropout at all is still the worst option in both
  rows.

### 3.7 Stage G — data augmentation

| Augmentation | CV F1 | Δ | Wins / 5 | Best epoch | Train/val F1 gap |
|---|---|---|---|---|---|
| none | 0.675 | **−0.080** | 0 | 4.4 | 0.20 (0.30 at the last epoch) |
| flip only | 0.709 | −0.047 | 0 | 6.4 | 0.15 |
| **full (baseline)** | **0.756** | – | – | 15.0 | 0.10 |

**Augmentation is the most effective regulariser in the whole grid.** Without it, the network memorises the
2,500 training images within ~10 epochs (train F1 → 1.0, train loss → 0) while the validation loss bottoms out
at epoch 3–4 and then rises (see [curves](results/runs/G_aug-none/curves.png)). Flip alone is not enough; the random
zoom / shift / rotation / colour jitter of `full` adds another +4.7 points.

Side observation: without augmentation the validation **F1 keeps rising slowly after the validation loss has
started to increase**. The model becomes over-confident on its mistakes (higher loss) while still getting a few more
images right. Early stopping on the loss therefore stops these runs a little too early. It does not change the
conclusion: even the best F1 in those curves (~0.70) is far below full augmentation.

Runs without augmentation are the cheapest overall (16 s vs 41 s per 5 folds), but only because they stop early.

### 3.8 Stage H — recurrence

| Model | CV F1 | Δ | Params | Disk |
|---|---|---|---|---|
| 3 conv + GRU over feature-map rows | 0.749 | −0.006 | **0.57 M** | 2.2 MB |
| 3 conv + LSTM over feature-map rows | 0.727 | −0.029 | 0.72 M | 2.8 MB |
| GRU directly on pixel rows (no conv) | 0.642 | −0.113 | 0.16 M | 0.6 MB |
| *reference: 3 conv, no RNN (baseline)* | *0.756* | – | *2.19 M* | *8.4 MB* |
| *reference: MLP on pixels* | *0.556* | – | *3.15 M* | *12.0 MB* |

- Recurrence **does not improve** an image classifier: the CNN + GRU is tied with the baseline, the LSTM is worse.
  Flowers have no natural top-to-bottom order that a sequence model could exploit.
- The CNN + GRU is, however, **4× smaller** for the same quality: the GRU summarises the 8 × 8 × 128 feature map
  into 128 numbers instead of flattening it into 8,192 inputs of a dense layer.
- The pixel-row GRU (no convolution) is much better than the MLP on pixels (0.642 vs 0.556) with 20× fewer
  parameters, since it shares weights across rows. It is still far behind any CNN.
- The LSTM is less stable across folds (std 0.030) and needs more parameters than the GRU for a worse result.

### 3.9 Summary: what mattered, ranked by effect size

| Factor | Effect on CV macro-F1 | Effect on cost |
|---|---|---|
| Convolutions (0 → 5 layers) | **+22 points** | small (0.19 → 0.44 s / epoch) |
| Activation: avoid sigmoid / tanh | up to +12 points | none |
| Augmentation (none → full) | **+8 points** | more epochs until early stopping |
| Image resolution 64 → 128 px + longer training (stage I) | **+6.4 points** | 3.6× per epoch, ~2× more epochs |
| Dropout (only without BN) | +2.8 points | none |
| Pooling (at equal depth) | +2–3 points | **4–60× fewer parameters, up to 9× faster** |
| Learning rate (1e-3 vs others) | +1.3–3 points | lower lr → more epochs |
| Batch normalisation | +1.4 points | +15 % per epoch |
| Hidden layers / neurons | ≈ 0 (noise) | wider = up to 7× more parameters |
| L1 / L2 (small) | ≈ 0 (noise); strong L1 −2.6 | none |
| Recurrence | ≈ 0 to −3 points | fewer parameters (GRU) |

---

## 4. Stage I — combining the winners

Stage I took the best variant of every stage: **5 conv + pooling, hidden 64-32, LeakyReLU, lr 1e-3, L1 1e-6 /
L2 1e-4, dropout 0.5 + BN, full augmentation, no RNN**.

| Experiment | Image size | Max epochs / patience | CV F1 | Best epoch (mean) | s / epoch | Total train time |
|---|---|---|---|---|---|---|
| `A_conv5_pool` (best single change) | 64 | 60 / 8 | 0.776 ± 0.012 | 20.0 | 0.44 | 61 s |
| `I_combined_64` | 64 | 60 / 8 | 0.775 ± 0.026 | 26.8 | 0.37 | 64 s |
| `I_combined_128` | 128 | 60 / 8 | 0.790 ± 0.034 | 26.4 | 1.33 | 229 s |
| **`I_combined_128_long`** | **128** | **100 / 15** | **0.839 ± 0.016** | **59.2** | 1.33 | 493 s |

Three lessons:

1. **The gains of the individual stages don't add up.** At 64 px the combined model (0.775) is no better than the
   best single change (0.776). Most stage "wins" were noise (§2), and several of them are different forms of
   regularisation that overlap (dropout, BN, L1 / L2).
2. **Resolution helps.** At 128 px the network sees petal shape and texture, not just colour blobs: +1.5 points
   with the same training budget.
3. **The early stopping budget was the real bottleneck at 128 px.** With patience 8 the validation loss at 128 px
   was noisy enough to trigger early stopping around epoch 26–34 in most folds (and a large std of 0.034). With
   patience 15 the folds trained to epoch ~59 on average and the score jumped by **+4.9 points** with a much lower
   std (0.016). The [curves](results/runs/I_combined_128_long/curves.png) show validation F1 still slowly rising
   around epoch 50–60. More epochs would probably still help a little.

---

## 5. Training time, parameters and size on disk

![time vs F1](results/analysis/f1_vs_time.png)

- **Disk size is exactly 4 bytes × parameters** (float32 `state_dict`): 134.3 M params → 512 MB,
  2.19 M → 8.4 MB, 1.24 M → 4.8 MB. The architecture (not the training settings) determines the size.
- **Time per epoch** depends almost only on the convolutional part and the resolution:
  MLP 0.19 s < pooled CNNs 0.3–0.5 s < 128 px 1.33 s < unpooled CNNs 0.7–3.1 s. Activation, L1 / L2, dropout and the
  learning rate don't change it. BatchNorm costs ~15 %.
- **Total training time** = time per epoch × number of epochs, and the number of epochs is decided by early stopping.
  Anything that makes learning slower (low lr, tanh, more hidden layers, a stronger regulariser) increases the total
  time even when the cost per epoch is the same.
- The **best quality per second** comes from the pooled 4–5-layer CNNs at 64 px (~0.76–0.78 in 40–60 s for 5 folds).
  The final model costs ~8× more time for +6 points.

---

## 6. Learning curves and confusion matrices — interpretation

Every experiment has `curves.png` (train / validation loss and macro-F1 per epoch, thin lines = folds, bold = mean,
dots = early-stopping epoch) and `confusion_matrix.png` (pooled over the 5 validation folds) in
[results/runs/](results/runs/). The recurring patterns:

| Pattern in the curves | Experiments | Meaning |
|---|---|---|
| Train loss → 0, val loss rises after epoch 3–4, large F1 gap (0.2–0.3) | `G_aug-none`, `G_aug-flip` | Strong **overfitting**: memorising the training images |
| Train and val curves close together, both low and very jumpy | `C_sigmoid` | **Underfitting** + unstable optimisation (saturating activation) |
| Train and val decrease together, moderate gap (~0.10), val loss flattens around epoch 15–25 | baseline and most of stages B–F | Healthy fit; early stopping catches the point where val loss stops improving |
| Steep, noisy validation curve, early stop at different epochs per fold | `D_lr0.01`, `A_conv6_pool` | Learning rate too large / deep net less stable; fold results vary more |
| Slowly rising curves, best epoch late | `D_lr0.0001`, `C_tanh`, `B_h3_64` | Slow convergence; costs epochs, not quality per se |
| Large gap, val loss plateaus high | `A_conv*_nopool` | Too many parameters for 2,500 images: overfitting to pixel positions |
| Val loss noisy but trending down for 60+ epochs | `I_combined_128_long` | Underfitted at patience 8; needed a longer budget |

Every experiment reached early stopping before the epoch limit, except one fold of the MLP (`A_conv0`), which
was still improving slowly at epoch 60 (it would not get anywhere near the CNNs anyway).

**Confusion matrices.** The structure is the same for almost all 58 models; only the size of the errors changes. The
average number of out-of-fold errors per model, by (true → predicted):

| True → predicted | Errors per model (of 3,119) |
|---|---|
| tulips → roses | 108 |
| roses → tulips | 100 |
| dandelion → sunflowers | 64 |
| daisy → dandelion | 57 |
| dandelion → daisy | 55 |
| roses → daisy | 39 |
| sunflowers → dandelion | 39 |

- **Roses ↔ tulips is by far the dominant confusion.** Both come in the same colours (red, pink, white, yellow), have
  cup-shaped closed blooms and similar foliage. At 64 px the fine petal structure that separates them is mostly lost.
- **Dandelion ↔ sunflowers**: both yellow, radial, with a darker centre; scale is the main difference and is not
  visible in a cropped photo.
- **Daisy ↔ dandelion**: both radial "star" flowers in grass; white dandelion seed heads look like white daisies.
- **Sunflowers** are the easiest class (OOF F1 0.82 baseline / 0.90 best model), **roses** the hardest
  (0.68 / 0.75).

Per-class OOF F1:

| Model | daisy | dandelion | roses | sunflowers | tulips |
|---|---|---|---|---|---|
| MLP on pixels (`A_conv0`) | 0.52 | 0.57 | 0.48 | 0.68 | 0.53 |
| Baseline | 0.76 | 0.79 | 0.68 | 0.82 | 0.73 |
| `I_combined_128_long` | 0.85 | 0.88 | 0.75 | 0.90 | 0.81 |
| ConvNeXt-Tiny (bonus) | 0.98 | 0.98 | 0.93 | 0.97 | 0.94 |

Even the pretrained ConvNeXt keeps the same weak spot: 37 tulips → roses and 24 roses → tulips are half of its 121
OOF errors.

---

## 7. Best model: architecture, tensor shapes, parameters

Full output: [results/final/own_model/model_summary.txt](results/final/own_model/model_summary.txt) (torchinfo +
forward-hook trace).

| Block | Output shape | Parameters |
|---|---|---|
| Input | 3 × 128 × 128 | – |
| Conv 3×3 (32) + BN + LeakyReLU + MaxPool | 32 × 64 × 64 | 928 |
| Conv 3×3 (64) + BN + LeakyReLU + MaxPool | 64 × 32 × 32 | 18,560 |
| Conv 3×3 (128) + BN + LeakyReLU + MaxPool | 128 × 16 × 16 | 73,984 |
| Conv 3×3 (256) + BN + LeakyReLU + MaxPool | 256 × 8 × 8 | 295,424 |
| Conv 3×3 (256) + BN + LeakyReLU + MaxPool | 256 × 4 × 4 | 590,336 |
| Flatten | 4,096 | – |
| Linear 64 + BN + LeakyReLU + Dropout 0.5 | 64 | 262,272 |
| Linear 32 + BN + LeakyReLU + Dropout 0.5 | 32 | 2,112 |
| Linear 5 (logits) | 5 | 165 |
| **Total** | | **1,243,781** (4.8 MB, 279 M multiply-adds per image) |

71 % of the parameters are in the last two conv layers, 21 % in the first dense layer. Training: Adam lr 1e-3,
L1 1e-6, L2 1e-4, batch 64, full augmentation. Retrained on all 3,119 CV images for 59 epochs (the mean
early-stopping epoch of its folds) in **99 s** on the GPU.

---

## 8. Hold-out test set (551 images, used once)

| | Retrained single model | Ensemble of 5 fold models |
|---|---|---|
| macro-F1 | 0.848 | **0.874** |
| accuracy | 0.851 | 0.875 |
| daisy F1 (recall) | 0.84 (0.77) | 0.90 (0.91) |
| dandelion F1 | 0.90 | 0.90 |
| roses F1 (recall) | 0.80 (0.90) | 0.82 (0.79) |
| sunflowers F1 | 0.89 | 0.92 |
| tulips F1 (recall) | 0.80 (0.74) | 0.84 (0.86) |

Confusion matrices: [single model](results/final/own_model/test_cm_retrained_on_all_CV_data.png),
[ensemble](results/final/own_model/test_cm_ensemble_of_5_fold_models.png).

- The single model has a bias toward "roses": it predicts roses for 17 tulips and 8 daisies (roses precision only
  0.73). The ensemble averages out such individual biases, which is why it gains most on daisy and tulips.
- CV (0.839) → test (0.848 / 0.874): no sign of over-fitting the model selection. Note that the CV numbers are
  slightly optimistic in principle, because the same validation fold is used for early stopping and for scoring; the
  test result shows the effect is small.

---

## 9. Images misclassified by most models

For every image of the CV part (3,119), we counted how many of the **58 own models** misclassified it in their
out-of-fold prediction (each model predicts every image exactly once, from the fold where the image was not used for
training).

| Misclassified by | Images |
|---|---|
| all 58 models | **70** (2.2 %) |
| ≥ 90 % of models | 250 |
| ≥ 75 % of models | 434 |
| ≥ 50 % of models | 744 |

Among the images missed by ≥ 75 % of the models: roses 114, tulips 113, dandelion 96, daisy 70, sunflowers 41.
The full list of the 70 images is in [results/analysis/hardest_images.json](results/analysis/hardest_images.json).

![Images misclassified by all 58 models](results/analysis/hardest_images.png)

*First 24 of the 70 images that every one of our models misclassified. Below each image: the true label, the
prediction most of our models made, and the prediction of the pretrained ConvNeXt (red title = ConvNeXt is wrong
too).*

Why these images are hard — they fall into a few groups:

1. **The flower is tiny or not the subject.** A church with one daisy in the grass (#367), a supermarket façade with a
   few dandelions (#677), a garden with small roses (#1562), a meadow full of tiny daisies (#306), a child's hand
   holding a dandelion (#750). After downscaling to 64 px the flower is only a few pixels; the models classify the
   scene (grass, sky, colours), not the flower.
2. **Colour points to another class.** Our CNNs rely heavily on colour. Yellow dandelions are taken for sunflowers
   (#647, #825, #973), a pink daisy for a tulip (#51), orange/pink gerberas for roses or tulips (#441, #480).
3. **Unusual viewpoint or extreme close-up.** The underside of a daisy against the sky (#410, #423), a macro of the
   centre of a daisy that looks like a sunflower head (#139), petals with a water drop (#433), a dandelion
   backlit from below (#1015).
4. **Artwork / heavy editing.** A painting of daisies on a red background (#535), a strongly colour-graded photo
   (#567).
5. **Questionable labels.** Several "daisy" images are actually gerberas or other daisy-like flowers (#258, #441,
   #480); #92 is a closed pink bellis bud that looks like a tulip; #1375 (labelled dandelion) shows purple buds that
   are not dandelions; #365 is a bouquet dominated by red roses but labelled daisy. No model can be "right" here, and
   for a few of them ConvNeXt also disagrees with the label.

The pretrained ConvNeXt gets **53 of these 70** right: groups 1–4 are mostly a problem of resolution and of having
learned from only 2,500 images. What remains for ConvNeXt are mainly group 5 (label noise / ambiguous images) and
real tulip ↔ rose ambiguity. Conversely, 65 of the ConvNeXt's 121 OOF errors are also among the images that ≥ 75 %
of our own models get wrong: hard images are hard for every model.

---

## 10. CPU vs GPU

Same 4 architectures, 10 epochs, fold 0, 64 px ([results/benchmark.csv](results/benchmark.csv)).
CPU: **Intel Core i9-14900HX** (24 threads). GPU: **NVIDIA GeForce RTX 4060 Laptop GPU** (8 GB).

| Model | Params | CPU s / epoch | GPU s / epoch | Speed-up | Total 10 epochs CPU / GPU |
|---|---|---|---|---|---|
| MLP on pixels (0 conv) | 3.15 M | 0.27 | 0.12 | **2.3×** | 2.9 s / 1.3 s |
| Baseline CNN (3 conv) | 2.19 M | 2.02 | 0.30 | **6.8×** | 22.4 s / 3.5 s |
| Deep CNN (6 conv) | 2.62 M | 2.71 | 0.36 | **7.5×** | 29.8 s / 4.3 s |
| 3 conv + GRU | 0.57 M | 2.07 | 0.31 | **6.8×** | 22.8 s / 3.5 s |

- The GPU advantage grows with the amount of **convolution** work: the MLP is mostly a single matrix multiplication
  on a small batch, which a 24-thread CPU handles well, so the GPU is only ~2× faster. Convolutions on
  64 × 64 feature maps are where the GPU's parallelism pays off (7–7.5×).
- The first epoch is ~2× slower on the GPU than the following ones (cuDNN selects algorithms, memory is allocated).
- CPU and GPU reach practically the same validation F1 after 10 epochs (differences ≤ 0.02 come from different
  floating-point order, not from quality).
- At the CPU speed, the whole grid (~69 min on the GPU) would have taken roughly **7–8 hours**.

---

## 11. Bonus: pretrained ConvNeXt-Tiny

| | Value |
|---|---|
| CV macro-F1 | **0.961 ± 0.004** (best of all experiments, also the most stable across folds) |
| Test macro-F1 (ensemble of 5) | **0.972**, accuracy 0.973 — 15 errors in 551 images |
| Best epoch | 4 (early stop at ~8) — converges almost immediately from ImageNet features |
| Train/val F1 gap | 0.04 |
| Parameters / disk | 27.8 M / 106 MB per model |
| Time | 8.7 s / epoch at 224 px with mixed precision, 346 s for 5 folds |

Transfer learning removes the main limitation of our models: they have to learn "what a flower petal looks like"
from 2,500 small images, whereas ConvNeXt brings features learned on 1.2 M ImageNet photos. It also uses
224 px images. The cost is a 22× larger model and ~6.5× more time per epoch than our best CNN.
**We still need to confirm with the instructor that a pretrained model counts for the bonus**; if not, our
submission number is the own-model ensemble (test macro-F1 **0.874**).

---

## 12. Conclusions

1. **Architecture beats tuning.** Convolutions + pooling (+22 points), augmentation (+8) and resolution
   (+6.4) explain almost all of the improvement. Hidden-layer sizes, L1 / L2, dropout (with BN) and activation choice
   within the ReLU family are within fold noise.
2. **Bigger is not better.** Our best model has 1.24 M parameters; the 134 M-parameter unpooled network is worse,
   9× slower per epoch than the pooled baseline and 100× larger on disk than our best model.
3. **Regularisation is needed, but one strong regulariser is enough.** Augmentation dominates; BN makes dropout
   mostly redundant; weight penalties barely matter.
4. **Staged search has limits.** Winners of separate stages don't combine additively, and margins of 0.001–0.01 are
   not real wins. The biggest stage-I gain came from something outside the grid: the training budget
   (patience 8 → 15).
5. **The remaining errors are structural**: roses ↔ tulips colour/shape overlap, tiny flowers in large scenes and
   some label noise. A pretrained network fixes most of the first two, not the third.

### What we would try next

- ~~Train the best model longer (val F1 was still rising) and at 160–224 px.~~ Done in §13: +2.7 to +3.7 points CV.
- Early stopping on validation **F1** instead of loss. ~~Or a learning-rate schedule (cosine / ReduceLROnPlateau),
  to deal with the noisy validation loss at 128 px.~~ Cosine schedule done in §13.
- Repeat the top 3–4 configs with a second seed to separate real effects from noise.
- ~~Test-time augmentation (average over flips / crops), which helps in the same way as the fold ensemble.~~ Done in
  §13: flip TTA gives ≈ 0, because the models are already trained with flips. Crops were not tried.

---

## 13. Bonus boost: better recipe, own residual CNN, bigger backbones, ensembles

After the grid we tried to raise the bonus score on the **same folds and test set**, for both model families (in case
pretrained models don't count). Code, all tables and the per-fold results: **[boost/README.md](boost/README.md)**;
how every model works and what each choice means: **[boost/BOOST_EXPLAINED.md](boost/BOOST_EXPLAINED.md)**;
outputs in [boost/results/](boost/results/) (same structure as `results/`, including `experiments.csv`). Run on the same RTX 4060 Laptop GPU (scratch 129 min, pretrained 59 min).

**What changed.** Training recipe: AdamW, warm-up + cosine learning-rate decay, label smoothing 0.1, MixUp / CutMix
(scratch only), mixed precision. **ResFlowerNet**: our own residual CNN (stem + 4 stages of residual blocks, global
average pooling instead of flatten). Bigger ImageNet backbones. Flip TTA. Ensembles across architectures, **chosen
only by the out-of-fold macro-F1 on the CV images**; the test set is used once per model, to report.

### 13.1 From scratch

| Model | Input | Params | CV macro-F1 | Test (5 fold models) |
|---|---|---|---|---|
| lab4 `I_combined_128_long` | 128 px | 1.2 M | 0.839 ± 0.016 | 0.874 |
| Same architecture, new recipe (`S_flowernet_recipe_128`) | 128 px | 1.2 M | 0.866 ± 0.011 | 0.897 |
| ResFlowerNet (`S_resflownet_160`) | 160 px | 7.7 M | 0.870 ± 0.012 | 0.930 |
| ResFlowerNet-L (`S_resflownet_large_192`) | 192 px | 12.3 M | **0.877 ± 0.014** | 0.919 |
| **Ensemble of all 4 (submission, chosen by CV)** | | | **0.895** (OOF) | **0.916** (acc 0.915) |

- **The training recipe was the bottleneck, not the architecture**: the same 1.2 M-parameter network gains
  **+2.7 points** CV from the recipe alone. This confirms §4: the grid's models were limited by their training budget.
- Residual blocks + global average pooling + higher resolution add another +0.4 (160 px) to +1.0 points (192 px).
  The large model is ahead of or tied with the others on every fold, but it costs 8× the time (16 min per fold).
- **The ensemble adds +1.9 points CV** over the best single model. Even the weaker lab4 model improves it, because its
  errors differ from those of the residual networks.
- Test-set errors: 69 → **47 of 551**. Roses ↔ tulips is still the main confusion (12 of the 47).

### 13.2 Pretrained

| Backbone | Params | CV macro-F1 | Test (5 fold models) |
|---|---|---|---|
| ConvNeXt-Tiny (§11) | 27.8 M | 0.961 ± 0.004 | 0.972 |
| ConvNeXt-Small | 49.5 M | **0.970 ± 0.005** | 0.981 |
| EfficientNetV2-S | 20.2 M | 0.963 ± 0.006 | 0.987 |
| ConvNeXt-Base | 87.6 M | 0.968 ± 0.003 | 0.980 |
| **Ensemble Small + EfficientNetV2-S + Base (submission, chosen by CV)** | | **0.975** (OOF) | **0.987** (acc 0.987) |

- Small beats Tiny on all 5 folds; Base (1.8× Small's size) is **not** better than Small. As in §12 ("bigger is not
  better"), on 3,119 images extra capacity stops paying off.
- Test-set errors: 15 → **7 of 551**, spread over all classes.

### 13.3 What it means

1. **Ensembles of different architectures beat bigger single models** in both tracks, at no extra training cost
   (the fold models already exist).
2. **Flip TTA gives nothing** to models trained with random flips.
3. **Test scores of single models disagree with their CV ranking** (e.g. EfficientNetV2-S: lowest CV, best test).
   With 551 test images one error is 0.2 points, and the standard error is ≈ 1.2 points (scratch) / 0.5 points
   (pretrained). That is why every choice was made on the 3,119 CV images and the test set was only reported.
4. **Averaging follows the majority.** Of the 70 images that all 58 lab4 models missed (§9), ResFlowerNet-L alone
   gets 18 right but the scratch ensemble only 8; the pretrained models get 49–56 right
   ([hardest_images_check.csv](boost/results/analysis/hardest_images_check.csv)). Ensembles win on the images where
   their members disagree, not on the ones they all find hard.
5. **Bonus number to report:** **0.987** test macro-F1 if pretrained models are allowed, otherwise **0.916** for our
   own models trained from scratch.

![quality vs training time, lab4 and boost](boost/results/analysis/f1_vs_time.png)
