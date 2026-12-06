# Lab 4 — Documentation

What we did for Lab 4, the decisions we made and why. Update this file whenever something changes.

- Requirements: [L4_en.md](L4_en.md)
- Setup, run instructions and file overview: [README.md](README.md)
- Original plan: [PLAN.md](PLAN.md)

> **Status (2026-12-02):** the full run finished on the teammate's PC (i9-14900HX + RTX 4060 Laptop GPU, ~85 min).
> Results and their interpretation: **[ANALYSIS.md](ANALYSIS.md)**. Best own model: CV macro-F1 0.839, test macro-F1
> 0.848 (single) / 0.874 (ensemble of the 5 fold models). Bonus ConvNeXt-Tiny: test macro-F1 0.972.
>
> **Update (2026-12-06), bonus boost ([boost/README.md](boost/README.md), ANALYSIS.md §13):** better recipe, own
> residual CNN and ensembles. Test macro-F1 **0.916** trained from scratch, **0.987** with pretrained backbones.

---

## 1. Task

Classify the 5 flower species of **tf_flowers** with neural networks built in PyTorch. Run a grid search over the
architecture (hidden / conv / pooling layers, neurons, activation, batch norm, recurrence) and the training
(learning rate, L1 / L2, dropout, augmentation, early stopping) with 5-fold cross-validation. Report quality, training
time, parameter counts, model sizes on disk, training curves, confusion matrices, images that most models misclassify,
and CPU vs GPU time.

## 2. Overall workflow

```
run_all.py (GPU machine, one command, resumable)
  prep → grid (BASE + stages A..H) → combined (stage I) → final (test set) → benchmark (CPU vs GPU) → bonus
                                  │
                       results/ (committed) ──► ANALYSIS.md + make_analysis_figures.py (any machine)
```

**Why a script and not notebooks for training:** the run takes hours on someone else's PC. A script runs unattended,
logs to a file, and can **resume** after a crash or reboot: every finished experiment writes `summary.json`, and
started again, the runner skips those. Each experiment is wrapped in `try/except`, so an out-of-memory error in one
experiment doesn't stop the overnight run.

---

## 3. Data

| Decision | Value | Why |
|---|---|---|
| Source | `flower_photos.tgz` from `download.tensorflow.org` (the archive TFDS's `tf_flowers` is built from) | Same data as the TFDS link, with no TensorFlow installation needed |
| Size | 3,670 JPEGs: daisy 633, dandelion 898, roses 641, sunflowers 699, tulips 799 | Slightly imbalanced, so **macro-F1** is the main metric (every class weighs the same) |
| Resizing | Shorter side → N, centre crop N × N; **N = 64** for the grid, 128 for stage I, 224 for the bonus | The assignment allows downscaling. At 64 px a whole experiment (5 folds) takes minutes, so ~55 experiments fit in one night |
| Caching | All images as one `uint8` tensor (`processed_data/flowers_64.pt`, 45 MB) that is moved to the GPU once | No JPEG decoding and no DataLoader worker processes (these are a frequent source of problems on Windows). Epochs take seconds |
| Hold-out test set | 15 % stratified (551 images), seed 42 | Never used for any choice. Evaluated **once**, at the end, for the final model |
| Cross-validation | Stratified 5-fold on the other 85 % (3,119 images), seed 42 | Required by the assignment. The folds are saved in `processed_data/splits.json` and **committed**, so every experiment on every machine uses exactly the same splits |
| Normalisation | ImageNet mean / std | Neutral choice. It is also required by the pretrained bonus model, so all models see the same input |

### Augmentation (on the GPU, batched)

| Level | Transformations |
|---|---|
| `none` | – |
| `flip` | random horizontal flip |
| `full` (baseline) | flip + random zoom (crop 75–100 % of the side) and shift + rotation ±15° + brightness / contrast / saturation ±20 % |

No vertical flip and no hue change: flowers are photographed upright, and colour is the most important cue for
separating the classes (a red tulip vs. a yellow one would become a different "kind" of image). Augmentation is
applied only to training batches, never to the validation or test data.

---

## 4. Model and training

### 4.1 One configurable network (`common.FlowerNet`)

```
[Conv3×3 → (BatchNorm) → activation → (MaxPool 2×2)] × n_conv     n_conv = 0..6, filters 32-64-128-256-256-256
→ (row RNN: GRU / LSTM over the rows of the feature map, last hidden state, 128 units)
→ flatten
→ [Linear → (BatchNorm) → activation → Dropout] × n_hidden          n_hidden = 1..3
→ Linear(5)
```

- `n_conv = 0` is a plain MLP on the raw pixels: the reference for "do convolutions help?".
- Pooling is only applied while the feature map is ≥ 8 px. Six pooled blocks would otherwise shrink 64 px down to
  1 px.
- **Recurrence:** the feature map `(C, H, W)` is read as a sequence of H rows, each a vector of size C·W, into a GRU or
  LSTM. One extra experiment uses a GRU directly on the pixel rows (no convolution).
- **L2** = `weight_decay` of Adam. This is the classic coupled L2: it adds `λ₂·w` to the gradient, the same as adding
  `λ₂/2·Σw²` to the loss. **L1** = `λ₁·Σ|w|` is added to the loss. Both apply only to weight matrices, not to biases
  or BatchNorm parameters.

### 4.2 Training protocol (identical for every experiment)

| Setting | Value | Why |
|---|---|---|
| Optimiser | Adam, batch size 64 | Robust default; the learning rate is a grid dimension |
| Loss | Cross-entropy | – |
| Epochs | max 60, **early stopping** on the validation loss, patience 8, best weights restored | 60 epochs is the assignment's reference run. Validation loss is smoother than F1, so it is less likely to stop on noise |
| Seed | `42 + fold`, for weight initialisation and shuffling | Folds are comparable across experiments |
| Logged per epoch | running train loss; train and validation loss / macro-F1 in eval mode; validation accuracy; epoch and train-phase time | Train metrics in eval mode (no dropout, no augmentation) make the train/validation gap a fair measure of overfitting |
| Logged per experiment | mean ± std of the fold macro-F1 (at the restored epoch), pooled out-of-fold macro-F1, mean early-stop epoch, train time (total and per epoch), parameter count, `state_dict` size on disk | – |

Timings use `torch.cuda.synchronize()`, otherwise GPU times would be meaningless. GPU runs are not bit-identical
(cuDNN), but all grid runs happen on the same GPU, so they stay comparable.

### 4.3 The grid: staged "one factor group at a time"

A full Cartesian grid over all the factors in the assignment would be over 100,000 configurations × 5 folds, which is
impossible. We start from a reasonable **baseline** and vary **one group** of hyperparameters at a time (a small full
grid inside each group). Then stage I combines the winners. Because only one thing changes per comparison, every
stage directly answers *"how does this hyperparameter affect quality and training time?"*.

**Baseline:** 3 conv (32-64-128) + max pooling + BatchNorm + ReLU, 1 hidden layer of 256, dropout 0.3, lr 1e-3,
no L1 / L2, full augmentation, 64 px.

| Stage | Varies | Values | # |
|---|---|---|---|
| A | conv layers × pooling | 0, 1, 2, 4, 5, 6 with pooling; 1, 2, 3 without | 9 |
| B | hidden layers × neurons | 1–3 layers, first layer 64 / 128 / 256 / 512, each further layer half as wide | 11 |
| C | activation | LeakyReLU, ELU, GELU, Tanh, Sigmoid | 5 |
| D | learning rate | 1e-2, 3e-3, 3e-4, 1e-4 | 4 |
| E | L1 × L2 | {0, 1e-6, 1e-5} × {0, 1e-4, 1e-3}, plus L1 = 1e-4 | 9 |
| F | dropout × BatchNorm | {0, 0.1, …, 0.5} × {with, without} | 11 |
| G | augmentation | none, flip only | 2 |
| H | recurrence | CNN + GRU, CNN + LSTM, GRU on pixel rows | 3 |
| I | winners of A–H combined | at 64 px; at 128 px; at 128 px with max 100 epochs and patience 15 | 3 |

Total: 1 + 54 + 3 = **58 experiments × 5 folds = 290 trainings**. Configurations identical to the baseline are not
repeated; the baseline is the reference in every stage.

- Without pooling only 1–3 conv layers are tested. The flattened vector grows 4× per missing pooling layer: 3 conv
  layers without pooling at 64 px give 128·64·64 = 524k inputs, i.e. **134 M parameters** in the first dense layer
  (vs. 2.2 M for the baseline). That is a result in itself (parameter count and disk size).
- Stage I takes the winner of each stage by mean CV macro-F1. A recurrent part is only added if a recurrent
  experiment beat the baseline.

### 4.4 Final model and test set

The best experiment overall (mean CV macro-F1, stages BASE / A–I) is **retrained on all 3,119 CV images**, for as
many epochs as its folds needed on average until early stopping. It is evaluated **once** on the test set. For
comparison, the 5 fold models of the same experiment are also evaluated as an ensemble (averaged softmax).

---

## 5. Results

All results and their interpretation are in **[ANALYSIS.md](ANALYSIS.md)**. A step-by-step explanation of what each
stage A–H changes in the network (and why) is in **[STAGES_EXPLAINED.md](STAGES_EXPLAINED.md)**.

| Topic | Section of ANALYSIS.md |
|---|---|
| Effect of each hyperparameter (stages A–H) | §3 |
| Stage I (combined winners) | §4 |
| Training time, parameters and disk size | §5 |
| Curves and confusion matrices: interpretation | §6 |
| Best model: layer shapes and parameters | §7 |
| Test-set result | §8 |
| Images misclassified by most models | §9 |
| CPU vs GPU | §10 |
| Bonus: transfer learning | §11 |
| Bonus boost: recipe, ResFlowerNet, bigger backbones, ensembles | §13, explained in [boost/BOOST_EXPLAINED.md](boost/BOOST_EXPLAINED.md) |

The bonus model is an ImageNet-pretrained **ConvNeXt-Tiny** (torchvision), fine-tuned at 224 px: AdamW,
lr 1e-4, weight decay 0.05, max 15 epochs, patience 4, mixed precision. It uses the same folds and the same test set,
and the 5 fold models are evaluated as an ensemble. It is kept clearly separate from the main grid. **Still to confirm
with the instructor that pretrained models count for the bonus.**

---

## 6. Decision log

| Date | Decision |
|---|---|
| 2026-11-30 | Experiments run on a teammate's Windows PC with an NVIDIA GPU. All code is written and smoke-tested on a Mac; results come back via git |
| 2026-11-30 | Separate `lab4/.venv` + `requirements.txt` instead of the repo's poetry environment: PyTorch CUDA wheels come from their own index and differ per OS, so they don't belong in the shared lock file |
| 2026-11-30 | Dataset downloaded directly (no TensorFlow), cached at 64 / 128 / 224 px as tensors on the GPU |
| 2026-11-30 | Staged grid (≈ 58 experiments) instead of a full grid; 15 % hold-out test set + 5-fold CV with fixed, committed splits |
| 2026-12-01 | Full run on the teammate's RTX 4060 Laptop GPU (one crash of the PC, resumed from the saved summaries) |
| 2026-12-02 | Results analysed in ANALYSIS.md; extra outputs (hardest images, quality-vs-time chart) in `results/analysis/` |
| 2026-12-06 | STAGES_EXPLAINED.md added: plain explanation of every stage A–H (hyperparameters, variants, results) |
| 2026-12-06 | `make_analysis_figures.py` committed: re-creates `results/analysis/` (f1_vs_time.png, hardest_images.json / .png) from the committed results only |
| 2026-12-06 | Bonus boost in a separate folder `boost/` (reuses `common.py` unchanged, same folds and test set). Two tracks so the bonus counts either way: from scratch (new recipe + ResFlowerNet) and pretrained (ConvNeXt-Small / -Base, EfficientNetV2-S). Submission per track = the ensemble with the best out-of-fold macro-F1; the test set is not used for any choice |
| 2026-12-06 | Boost outputs brought to the lab4 structure (`experiments.csv`, `oof_pred.npy`, `model_summary.txt` for every model, test reports, `analysis/`) by a `report` step; BOOST_EXPLAINED.md explains every boost model and choice |

---

## 7. Requirements checklist

| Requirement | Where | Status |
|---|---|---|
| PyTorch + GPU set up | README, `check_env.py` | ✅ |
| Flowers dataset, downscaled / batched | `common.build_cache`, §3 | ✅ |
| Grid: 1–3 hidden layers, 0–6 conv, ± pooling, neurons | stages A, B | ✅ |
| Activations, learning rates, L1, L2 | stages C, D, E | ✅ |
| ± batch norm, recurrence, dropout 0–0.5 | stages F, H | ✅ |
| Augmentation | stage G, §3 | ✅ |
| Early stopping | §4.2 | ✅ |
| Vector / matrix sizes of the best model | `results/final/own_model/model_summary.txt` (torchinfo + hook trace) | ✅ |
| Parameter count per model | `experiments.csv: n_params` | ✅ |
| Effect on quality and training time | ANALYSIS.md §3–5 | ✅ |
| Save models, compare disk sizes | `experiments.csv: size_mb`, `models/` | ✅ |
| Train/val loss and macro-F1 per epoch, confusion matrix, **all** experiments | `results/runs/*/curves.png`, `confusion_matrix.png` | ✅ |
| Interpretation of the plots | ANALYSIS.md §6 | ✅ |
| Images misclassified by most models + explanation | ANALYSIS.md §9, `results/analysis/` | ✅ |
| 5-fold CV, same seed | `processed_data/splits.json` | ✅ |
| CPU vs GPU for 3–4 experiments, hardware noted | `results/benchmark.csv`, ANALYSIS.md §10 | ✅ |
| Bonus: best macro-F1 | ANALYSIS.md §8, §11, §13; `boost/` (test macro-F1 0.916 from scratch, 0.987 pretrained) | ✅ |
