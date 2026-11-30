# Lab 4 — Plan (Image classification with PyTorch, tf_flowers)

Requirements: [L4_en.md](L4_en.md). Once work starts, decisions and results go into `DOCUMENTATION.md`, setup and run
order into `README.md`.

> **Implemented (2026-11-30)**, with these changes to the plan below: the separate scripts (`01_data_prep.py`,
> `run_experiments.py`, `benchmark_cpu_gpu.py`) became **one resumable `run_all.py`**, so the teammate runs a single
> command and only one GPU session is needed (stage I picks the stage winners automatically). Stage counts were
> slightly adjusted (55 + 3 experiments). The analysis notebooks are written after the results are in. The current
> state is in [DOCUMENTATION.md](DOCUMENTATION.md) and [README.md](README.md).

---

## 0. Constraint: code here, run on the colleague's NVIDIA machine

| Where | What |
|---|---|
| **Our Macs** | Write all code. Smoke-test on CPU/MPS with a tiny config (1 fold, 2 epochs, 3 experiments). Analyse results in notebooks. |
| **Colleague's PC (NVIDIA GPU)** | Pull the repo, set up the environment from `README.md`, run the data prep script once, start the experiment runner (overnight if needed), run the CPU-vs-GPU benchmark, push `results/` back. |

Consequences for the design:

- **Long runs are Python scripts, not notebooks** (`python lab4/run_experiments.py`) → can run in a terminal over night,
  no kernel dying with a closed laptop lid, output logged to a file.
- **Resumable**: every finished experiment writes `results/runs/<exp_id>/`; the runner skips experiments that already
  have a `summary.json`. A crash or reboot only loses the experiment in progress.
- **Everything the analysis needs is small text/PNG** (CSV, JSON, PNG, `.npy` predictions) → committed to git and pushed
  back. Model files (`*.pt`) are git-ignored; their sizes are recorded in the CSV. The best model's weights are shared via
  a zip/Drive link if needed.
- **No machine-specific paths**: all paths relative to `lab4/` (`Path(__file__).parent`), device chosen automatically
  (`cuda` → `mps` → `cpu`) with a `--device` override (needed for the CPU-vs-GPU comparison).
- **Separate `lab4/requirements.txt`** instead of adding torch to `pyproject.toml`: PyTorch CUDA wheels come from a
  different index (`download.pytorch.org/whl/cuXXX`) and differ between Mac and Windows/Linux; putting them in the poetry
  lock would break installs on one of the two platforms.
- **Environment check script** (`check_env.py`): prints Python, torch, CUDA version, GPU name, and runs one forward pass
  on the GPU. The colleague runs it first and pastes the output into `DOCUMENTATION.md` (hardware is required for the
  CPU-vs-GPU section).

---

## 1. Dataset

- **tf_flowers**: 3,670 JPEGs, 5 classes (daisy 633, dandelion 898, roses 641, sunflowers 699, tulips 799) — slightly
  imbalanced → **macro-F1** is the right main metric (as the assignment says).
- Downloaded directly from the original archive (`flower_photos.tgz`, the same source TFDS uses) and loaded with
  `torchvision.datasets.ImageFolder` → **no TensorFlow installation needed**.
- **Preprocessing once, cached** (`01_data_prep.py`): resize every image (shorter side → N, center crop N×N) for
  N = 64 (main grid) and N = 128 (final runs), store as a `uint8` tensor file (`processed_data/flowers_64.pt` ≈ 45 MB,
  `flowers_128.pt` ≈ 180 MB). The whole dataset then sits in GPU memory → no JPEG decoding per epoch, epochs take
  seconds. This is the "downscale it" option from the assignment.
- **Splits (fixed seed 42, saved to `processed_data/splits.json`)**:
  - 15% stratified **hold-out test set** (≈ 550 images) — touched only once, for the final model.
  - Remaining 85% → **stratified 5-fold CV**, identical folds for every experiment (assignment note).
  - Early stopping and per-epoch validation curves use the validation fold of each split.

---

## 2. Code structure (`lab4/`)

| File | Purpose |
|---|---|
| `README.md` | Setup on the GPU machine (CUDA, venv, torch install command, env check), run order, expected runtimes, what to push back |
| `DOCUMENTATION.md` | Decisions, results, interpretation, requirements checklist (same format as Lab 2/3) |
| `requirements.txt` | torch/torchvision installed separately (see README), plus `torchinfo`, `scikit-learn`, `pandas`, `matplotlib`, `seaborn`, `tqdm` |
| `check_env.py` | Hardware/CUDA check (Section 0) |
| `common.py` | Paths, seeding, data loading, GPU augmentation, configurable model builder, training loop with early stopping, metrics, plotting helpers |
| `configs.py` | The experiment grid as a list of named configs, grouped by stage (Section 3) |
| `01_data_prep.py` | Download, resize, cache tensors, create splits |
| `run_experiments.py` | Runs all (or `--stage X`) experiments with 5-fold CV, resumable, writes per-experiment results and plots |
| `benchmark_cpu_gpu.py` | CPU vs GPU timing for 4 configs |
| `02_eda.ipynb` | Class distribution, sample images, image sizes |
| `03_results_analysis.ipynb` | Leaderboard; effect of each hyperparameter on macro-F1 and training time; params & disk size; plot gallery + interpretation |
| `04_best_model.ipynb` | Layer-by-layer tensor shapes and parameter count of the best model, retrain on full CV data, hold-out test evaluation, save/load demo |
| `05_misclassified.ipynb` | Images misclassified by most models + explanation |
| `06_bonus_transfer.ipynb` | Optional push for the best macro-F1 (Section 7) |
| `results/` | `experiments.csv`, `runs/<exp_id>/` (history, OOF predictions, plots), `benchmark.csv`, `logs/` |

---

## 3. Model and experiment grid

### 3.1 One configurable model

`build_model(cfg)` assembles:

```
[conv block] × n_conv        (n_conv ∈ 0..6; block = Conv3×3 → [BatchNorm] → activation → [MaxPool2])
→ [recurrent part]            (optional: feature-map rows as a sequence → GRU/LSTM, last hidden state)
→ Flatten
→ [Linear → [BatchNorm1d] → activation → Dropout] × n_hidden   (n_hidden ∈ 1..3)
→ Linear(5)
```

- `n_conv = 0` → plain MLP on raw pixels (baseline for "do convolutions help?").
- Filters double per block (32, 64, 128, 256, 256, 256).
- Pooling is only applied while the feature map is ≥ 4×4 (6 pooled blocks would shrink 64 px to 1 px).
- Without pooling the flattened vector becomes huge (e.g. 128×64×64 = 524k inputs to the first dense layer) → large
  parameter counts and disk sizes; that is itself one of the results to show.
- **L2** = `weight_decay` in the optimizer (AdamW-style decoupled vs. Adam's coupled noted in docs);
  **L1** = `λ₁ · Σ|w|` added to the loss manually.
- **Recurrence**: CNN feature map `(C, H, W)` read row by row as a sequence of H vectors of size C·W → GRU/LSTM. Also
  one pure-RNN experiment (`n_conv = 0`, image rows as sequence) for comparison.

### 3.2 Training protocol (identical for all experiments)

- Adam, batch size 64, cross-entropy, max **60 epochs**, **early stopping** on validation loss with patience 8,
  best weights restored.
- Per epoch logged: train/val loss, train/val macro-F1, val accuracy, epoch time.
- Per experiment logged: mean ± std of macro-F1 over 5 folds, mean best epoch, total training time, time per epoch,
  number of parameters, size of the saved `state_dict` on disk, out-of-fold predictions for every image.
- Augmentation on the GPU (batched): random horizontal flip, random resized crop, small rotation, color jitter.
- Seeds fixed per fold (`seed = 42 + fold`); `cudnn.benchmark = False`. GPU runs are not bit-identical to CPU runs —
  documented, not a problem for comparability since all grid runs happen on the same GPU.

### 3.3 Grid — staged "one factor at a time" around a baseline

A full Cartesian product of all factors would be > 100,000 configs × 5 folds — impossible. We use a staged grid search:
start from a reasonable baseline, vary one group of hyperparameters at a time (small grids inside each group), then
combine the best values. This also answers "how does each hyperparameter affect quality and training time?" cleanly,
since only one thing changes per comparison.

**Baseline**: 3 conv (32-64-128), MaxPool, BatchNorm, ReLU, 1 hidden layer of 256, dropout 0.3, lr 1e-3, no L1/L2,
light augmentation, 64×64.

| Stage | What varies | Values | # configs |
|---|---|---|---|
| A — conv depth & pooling | `n_conv` × pooling | 0..6 × {pool, no pool} (no-pool capped where memory explodes) | ~12 |
| B — dense head | `n_hidden` × neurons | {1, 2, 3} × {64, 128, 256, 512} | 12 |
| C — activation | activation | ReLU, LeakyReLU, ELU, GELU, Tanh, Sigmoid | 6 |
| D — learning rate | lr | 1e-2, 3e-3, 1e-3, 3e-4, 1e-4 | 5 |
| E — L1 / L2 | λ₁ × λ₂ | {0, 1e-5, 1e-4} × {0, 1e-4, 1e-3} | 9 |
| F — dropout & BN | dropout × BN | {0, 0.1, 0.2, 0.3, 0.4, 0.5} × {BN, no BN} | 12 |
| G — augmentation | augmentation | none, flip only, full | 3 |
| H — recurrence | RNN part | none, GRU, LSTM after CNN; pure RNN on pixels | 4 |
| I — combined | best of A–H, plus 64 vs 128 px, plus 2–3 runner-up combinations | — | ~6 |

**≈ 70 experiments × 5 folds ≈ 350 training runs.** Estimate at 64 px on a desktop/laptop RTX GPU: 10–40 s per run
→ roughly 1.5–4 hours in total; the 128 px runs in stage I cost more. Stages are run in order with
`--stage A`, ..., because stage I depends on the winners of A–H (chosen automatically by mean macro-F1, overridable).

---

## 4. Outputs per experiment (all experiments, as required)

Saved to `results/runs/<exp_id>/`:

- `curves.png`: train/val **loss** and train/val **macro-F1** per epoch — mean over folds with ±1 std band, early-stop
  epoch marked.
- `confusion_matrix.png`: confusion matrix of the out-of-fold predictions (every training image predicted exactly once
  by the fold model that did not see it), raw counts + row-normalised.
- `history.json`, `oof_pred.npy`, `summary.json`.
- `model_fold0.pt` (git-ignored) → disk size.

`03_results_analysis.ipynb` shows a gallery of all of them grouped by stage and interprets the typical patterns
(overfitting gap, effect of too high/low lr, effect of dropout/BN on the gap, which classes get confused: roses ↔ tulips
expected).

---

## 5. Specific assignment items

| Requirement | How |
|---|---|
| Print sizes of vectors/matrices for the best model | `torchinfo.summary(model, input_size=(1, 3, 64, 64))` (output shape and params per layer), plus a forward-hook printout of every intermediate tensor shape — both in `04_best_model.ipynb` |
| Total number of parameters per model | `sum(p.numel() for p in model.parameters())` → column in `experiments.csv` |
| Effect of hyperparameters on quality & time | Per-stage bar charts (macro-F1 ± std, time per epoch, total time, epochs to early stop) + scatter params vs. F1 and params vs. time |
| Save models, compare disk sizes | `torch.save(model.state_dict(), ...)`; size vs. param count plot (≈ 4 bytes/param); load-back demo in `04` |
| Plots for all experiments | Section 4 |
| Photos misclassified by most models | From the OOF predictions of all experiments: per image, fraction of models that got it wrong → show the top ~20 with true label, most common predicted label and error rate; explain (look-alike classes, multiple flower types in one photo, flower small/out of focus, unusual colour, possible label noise in tf_flowers) |
| 5-fold CV, same seed | `splits.json` created once and reused by every experiment |
| CPU vs GPU, 3–4 experiments | `benchmark_cpu_gpu.py`: 4 configs (MLP, small CNN, deep CNN, CNN+GRU), 1 fold, fixed 10 epochs (no early stopping, so the work is equal), both devices; report time/epoch and speedup, plus CPU and GPU model names |
| Early stopping | Section 3.2 |
| Augmentation | Stage G |

Final reporting: best config retrained on the full 85% (epochs = mean best epoch from CV), evaluated **once** on the
hold-out test set → macro-F1, confusion matrix, classification report. Also the 5-fold-model ensemble on the test set as
a comparison.

---

## 6. Workflow and order

1. **(us)** `common.py`, `configs.py`, `01_data_prep.py`, `run_experiments.py`, `check_env.py`,
   `requirements.txt`, `README.md`. Smoke-test locally with `--smoke` (1 fold, 2 epochs, 64 px, 3 configs).
2. **(us)** `02_eda.ipynb`.
3. **(colleague)** Setup per README → `check_env.py` → `01_data_prep.py` → `run_experiments.py --stage A..H`
   → `benchmark_cpu_gpu.py` → push `results/`.
4. **(us)** Look at A–H results; adjust stage I if something surprising shows up.
5. **(colleague)** `run_experiments.py --stage I` + final model + (optional) bonus notebook on GPU → push.
6. **(us)** `03`, `04`, `05` notebooks with interpretation; complete `DOCUMENTATION.md` and the requirements checklist.

Two GPU sessions at the colleague's place (steps 3 and 5); everything else is independent of the GPU.

---

## 7. Bonus (best macro-F1 among teams)

Own CNNs on tf_flowers typically reach roughly 0.75–0.85 macro-F1. The clearly stronger option is **transfer learning**
(ImageNet-pretrained ResNet-50 / EfficientNet / ConvNeXt from torchvision, fine-tuned at 224 px), which usually reaches
> 0.93. Plan: keep the required grid search with own networks as the main part, and add `06_bonus_transfer.ipynb` as a
separate, clearly labelled experiment — **to be confirmed with the instructor that pretrained models count for the
bonus**. If not allowed, the bonus effort goes into stage I (128 px, stronger augmentation, longer patience, fold
ensemble).

---

## 8. Open questions

- Colleague's OS (Windows/Linux) and GPU model → decides the exact CUDA/torch install command in the README.
- Are pretrained models allowed for the bonus?
- Step-by-step agreement per file (as in Lab 2) or full autonomy (as in Lab 3)?
