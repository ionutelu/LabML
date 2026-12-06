# Lab 4 — Image classification with PyTorch (tf_flowers)

Requirements: [L4_en.md](L4_en.md) · Decisions and results: [DOCUMENTATION.md](DOCUMENTATION.md) · Original plan: [PLAN.md](PLAN.md)

All experiments run **on one machine with an NVIDIA GPU** (Windows). The code was written and smoke-tested on a Mac. The
results come back through git and are analysed in [ANALYSIS.md](ANALYSIS.md) (stage-by-stage explanation in
[STAGES_EXPLAINED.md](STAGES_EXPLAINED.md)), on any machine.

---

## For the person running the experiments (Windows + NVIDIA GPU)

You need: Windows 10/11, an NVIDIA GPU with an up-to-date driver, **≥ 8 GB free disk space**, Git, and an internet
connection (about 330 MB of downloads: the dataset and the pretrained model for the bonus).
The run takes **several hours (probably 3–6)**, so it's best to start it in the evening and let it run overnight.

All commands below are for **PowerShell, run from the repository root** (the `LabML` folder).

### 1. Get the code

```powershell
git pull
```

### 2. Python

Python **3.12** is the tested version; 3.10–3.13 also work. Check which versions you have:

```powershell
py --list
```

If 3.12 isn't listed, install it from <https://www.python.org/downloads/windows/> and tick **"Add python.exe to PATH"**.
Then create the Lab 4 virtual environment:

```powershell
py -3.12 -m venv lab4\.venv
lab4\.venv\Scripts\python -m pip install --upgrade pip
```

(Commands call `lab4\.venv\Scripts\python` directly, so you don't need to activate the venv. That also avoids
PowerShell's script-execution policy.)

### 3. Install PyTorch with CUDA

> **Important:** a plain `pip install torch` installs the **CPU-only** build on Windows. PyTorch must come from the
> CUDA index URL.

You don't need to install the CUDA Toolkit separately. The PyTorch wheels include the CUDA runtime; only the NVIDIA
**driver** has to be recent. Check the driver with:

```powershell
nvidia-smi
```

The top right of the output shows the highest CUDA version your driver supports. Install PyTorch:

```powershell
lab4\.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

`cu128` works for RTX 20xx, 30xx, 40xx and 50xx cards when the driver supports CUDA ≥ 12.8. If the install fails or
`nvidia-smi` shows a lower version, update the driver (GeForce Experience / nvidia.com), or take the exact command from
<https://pytorch.org/get-started/locally/> (Stable · Windows · Pip · Python · the newest CUDA your driver supports).

Then install the other packages:

```powershell
lab4\.venv\Scripts\python -m pip install -r lab4\requirements.txt
```

### 4. Check the setup

```powershell
lab4\.venv\Scripts\python lab4\check_env.py
```

It must end with **`READY`** and show your GPU name. If it says that PyTorch doesn't see a CUDA GPU, run
`lab4\.venv\Scripts\python -m pip uninstall -y torch torchvision`, then repeat step 3.

### 5. Smoke test (about 3–5 minutes)

```powershell
lab4\.venv\Scripts\python lab4\run_all.py --smoke
```

This downloads the dataset (~220 MB) and runs every part of the pipeline in a tiny version (1 experiment per stage,
2 folds, 2 epochs). It writes to `lab4\results_smoke\`, which is git-ignored and can be deleted afterwards. It must end
with `ALL DONE`.

### 6. The real run (several hours)

Before starting:

- **Stop the PC from going to sleep** while plugged in (otherwise the run pauses):
  `powercfg /change standby-timeout-ac 0` (to undo it later: `powercfg /change standby-timeout-ac 30`).
- Don't play games or run other GPU-heavy programs at the same time. That would distort the measured training times.

```powershell
lab4\.venv\Scripts\python lab4\run_all.py
```

Progress is printed and also written to `lab4\results\logs\run_<date>_<time>.log`.

The run is **resumable**. If it stops for any reason (crash, reboot, Ctrl+C), run the **same command** again: finished
experiments are skipped and only the one that was in progress starts over. If a single experiment fails (for example
out of GPU memory), the error is logged, the run continues, and the next start retries it.

The steps, in order: `prep` → `grid` (55 experiments × 5 folds) → `combined` (3) → `final` → `benchmark` (CPU vs GPU;
the CPU part is slow) → `bonus` (pretrained ConvNeXt). To run only some of them:
`lab4\.venv\Scripts\python lab4\run_all.py --steps benchmark bonus`.

### 7. Send the results back

When the log ends with `ALL DONE`:

```powershell
git add lab4/results
git commit -m "lab4: experiment results"
git pull --rebase
git push
```

Only `lab4/results/` needs to be committed: CSV, JSON, PNG, `.npy` predictions, the logs and the final model's weights
(about 10–50 MB in total). The dataset, the image caches and the weights of all the other experiments (`lab4/models/`,
a few GB) stay on your PC and are git-ignored. **Don't delete `lab4/models/`** until the analysis is finished, in case
we need a model again.

If anything fails, send us the log file from `lab4\results\logs\`.

---

## Structure

| File | Purpose |
|---|---|
| `run_all.py` | The whole pipeline, one command, resumable (steps listed above) |
| `common.py` | Data download / caching / splits, GPU augmentation, configurable model (`FlowerNet`), training loop with early stopping, plots |
| `configs.py` | The experiment grid: baseline, stages A–H (one hyperparameter group each), stage I (winners combined), benchmark and bonus configs |
| `check_env.py` | Environment check (GPU, packages, disk space) |
| `make_analysis_figures.py` | Re-creates `results/analysis/` (quality-vs-time chart, hardest images) from the committed results |
| `ANALYSIS.md` / `STAGES_EXPLAINED.md` | Results and their interpretation / plain explanation of every stage A–H |
| `requirements.txt` | Packages apart from PyTorch |
| `processed_data/splits.json` | **Fixed** test set and 5 CV folds (seed 42), committed. Every experiment and machine uses the same splits |
| `results/` | Everything the analysis needs (committed, see below) |
| `data/`, `processed_data/*.pt`, `models/` | Raw JPEGs, cached tensors, all weights (git-ignored, re-created by `run_all.py`) |

### `results/` layout

```
results/
  experiments.csv          one row per experiment: config, CV macro-F1, times, #params, size on disk
  runs/<exp_id>/           per experiment:
      summary.json           metrics (per fold too), config, confusion matrix
      history.json           per fold and epoch: train/val loss, train/val macro-F1, val accuracy, times
      curves.png             train/val loss and macro-F1 per epoch
      confusion_matrix.png   out-of-fold confusion matrix
      oof_pred.npy / oof_prob.npy   out-of-fold prediction for every CV image (-1 / NaN for test images)
  stage_I_choice.json      which stage winners were combined in stage I
  final/own_model/         best own model retrained on all CV images, evaluated once on the test set
  final/bonus/             pretrained model (5-fold ensemble) on the test set
  benchmark.csv            CPU vs GPU timings (+ benchmark_hardware.json)
  analysis/                quality-vs-time chart and hardest images (made by make_analysis_figures.py)
  hardware.json, logs/
```

### Run order for the analysis (any machine, after the results are pulled)

No GPU and no PyTorch are needed: everything reads only the committed `results/` and `processed_data/splits.json`.

1. [ANALYSIS.md](ANALYSIS.md): all results and their interpretation (stages A–I, time and size, test set, hardest
   images, CPU vs GPU, bonus). [STAGES_EXPLAINED.md](STAGES_EXPLAINED.md) explains every stage A–H step by step.
2. To re-create the figures in `results/analysis/` used by ANALYSIS.md §5 and §9:
   `python lab4/make_analysis_figures.py`. It needs only numpy, pandas, matplotlib and pillow
   (`pip install -r lab4/requirements.txt`), plus the photos in `lab4/data/` for the image grid
   (`python lab4/run_all.py --steps prep` downloads them; that step needs PyTorch).
