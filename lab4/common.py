"""Shared code for Lab 4 (tf_flowers image classification with PyTorch).

Contents: paths and constants, hardware info, data download / caching / splits, GPU augmentation, the configurable
model builder, the training loop with early stopping, experiment bookkeeping and plots.

Everything is written so that it runs unchanged on Windows + CUDA (the teammate's PC) and macOS (CPU / MPS):
pathlib paths only, no DataLoader worker processes (the whole dataset is a tensor in device memory), ASCII-only console
output.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import random
import subprocess
import tarfile
import time
import urllib.request
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split

# --------------------------------------------------------------------------------------------------------------------
# Paths and constants
# --------------------------------------------------------------------------------------------------------------------

LAB_DIR = Path(__file__).resolve().parent
DATA_DIR = LAB_DIR / "data"                      # raw JPEGs (git-ignored)
PROCESSED_DIR = LAB_DIR / "processed_data"       # cached tensors (git-ignored) + splits.json (committed)
RESULTS_DIR = LAB_DIR / "results"                # everything needed for the analysis (committed)
MODELS_DIR = LAB_DIR / "models"                  # saved weights (git-ignored, sizes are logged in the results)
SPLITS_PATH = PROCESSED_DIR / "splits.json"

DATA_URL = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
CLASSES = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]
N_CLASSES = len(CLASSES)

SEED = 42
N_FOLDS = 5
TEST_SIZE = 0.15

# ImageNet statistics: used for every model so that the pretrained bonus model sees the input it was trained on
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

# Filters of conv block i (doubling, capped at 256)
CONV_FILTERS = (32, 64, 128, 256, 256, 256)
RNN_HIDDEN = 128

# Models larger than this are not saved for every fold (disk space); fold 0 is always saved for the size comparison
MAX_PARAMS_ALL_FOLDS = 50_000_000
# GitHub refuses files > 100 MB
MAX_COMMIT_MB = 90

log = logging.getLogger("lab4")


def setup_logging(log_dir: Path, name: str = "run") -> Path:
    """Log to the console and to results/logs/<name>_<timestamp>.log."""
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.log"
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s  %(message)s", "%H:%M:%S")
    for handler in (logging.StreamHandler(), logging.FileHandler(path, encoding="utf-8")):
        handler.setFormatter(fmt)
        log.addHandler(handler)
    return path


# --------------------------------------------------------------------------------------------------------------------
# Hardware / device
# --------------------------------------------------------------------------------------------------------------------

def get_device(name: str | None = None) -> torch.device:
    """`name` overrides; otherwise cuda > mps > cpu."""
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def cpu_name() -> str:
    """Marketing name of the CPU (platform.processor() is not informative on Windows)."""
    try:
        system = platform.system()
        if system == "Windows":
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                capture_output=True, text=True, timeout=20,
            )
            if out.stdout.strip():
                return out.stdout.strip().splitlines()[0]
        elif system == "Darwin":
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5)
            if out.stdout.strip():
                return out.stdout.strip()
        elif system == "Linux":
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:  # noqa: BLE001 - best effort only
        pass
    return platform.processor() or "unknown"


def hardware_info() -> dict:
    info = {
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cpu": cpu_name(),
        "cpu_threads": torch.get_num_threads(),
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(
            gpu=props.name,
            gpu_memory_gb=round(props.total_memory / 1024**3, 1),
            cuda_version=torch.version.cuda,
            cudnn_version=torch.backends.cudnn.version(),
        )
    elif torch.backends.mps.is_available():
        info["gpu"] = "Apple MPS"
    return info


def sync(device: torch.device) -> None:
    """Wait for queued GPU work, so that wall-clock timings are correct."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False


# --------------------------------------------------------------------------------------------------------------------
# Data: download, cache, splits
# --------------------------------------------------------------------------------------------------------------------

def download_flowers() -> Path:
    """Download and extract the tf_flowers archive (same source TFDS uses). Returns the image root."""
    root = DATA_DIR / "flower_photos"
    if root.exists() and all((root / c).is_dir() for c in CLASSES):
        return root
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    archive = DATA_DIR / "flower_photos.tgz"
    if not archive.exists():
        log.info("Downloading %s (~220 MB) ...", DATA_URL)
        tmp = archive.with_suffix(".part")
        urllib.request.urlretrieve(DATA_URL, tmp)
        tmp.rename(archive)
    log.info("Extracting %s ...", archive.name)
    with tarfile.open(archive) as tar:
        members = [m for m in tar.getmembers() if m.isfile() and m.name.lower().endswith((".jpg", ".jpeg"))]
        tar.extractall(DATA_DIR, members=members)
    return root


def list_images(root: Path) -> tuple[list[str], np.ndarray]:
    """Deterministic file list (sorted by class, then file name) - the index used by splits.json."""
    paths, labels = [], []
    for label, cls in enumerate(CLASSES):
        files = sorted(p for p in (root / cls).iterdir() if p.suffix.lower() in (".jpg", ".jpeg"))
        paths += [f"{cls}/{p.name}" for p in files]
        labels += [label] * len(files)
    return paths, np.array(labels, dtype=np.int64)


def _load_resized(path: Path, size: int) -> np.ndarray:
    """Shorter side -> size, then centre crop size x size. Returns uint8 (3, size, size)."""
    from PIL import Image

    with Image.open(path) as img:
        img = img.convert("RGB")
        w, h = img.size
        scale = size / min(w, h)
        img = img.resize((max(size, round(w * scale)), max(size, round(h * scale))), Image.Resampling.BICUBIC)
        w, h = img.size
        left, top = (w - size) // 2, (h - size) // 2
        img = img.crop((left, top, left + size, top + size))
        return np.asarray(img, dtype=np.uint8).transpose(2, 0, 1).copy()


def cache_path(size: int) -> Path:
    return PROCESSED_DIR / f"flowers_{size}.pt"


def build_cache(size: int) -> Path:
    """Resize every image once and store all of them as one uint8 tensor (N, 3, size, size)."""
    path = cache_path(size)
    if path.exists():
        return path
    root = download_flowers()
    paths, labels = list_images(root)
    log.info("Resizing %d images to %dx%d ...", len(paths), size, size)
    images = np.stack([_load_resized(root / p, size) for p in paths])
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"x": torch.from_numpy(images), "y": torch.from_numpy(labels), "paths": paths, "size": size}, path)
    log.info("Saved %s (%.0f MB)", path.name, path.stat().st_size / 1024**2)
    return path


def make_splits() -> dict:
    """15 % stratified hold-out test set + stratified 5-fold CV on the rest, fixed seed. Created once, reused always."""
    root = download_flowers()
    paths, labels = list_images(root)
    if SPLITS_PATH.exists():
        splits = json.loads(SPLITS_PATH.read_text())
        if splits["paths"] != paths:
            raise RuntimeError(
                "The image files on disk do not match processed_data/splits.json. "
                "Delete lab4/data and lab4/processed_data/*.pt and run again (do NOT delete splits.json)."
            )
        return splits
    idx = np.arange(len(paths))
    cv_idx, test_idx = train_test_split(idx, test_size=TEST_SIZE, stratify=labels, random_state=SEED)
    cv_idx, test_idx = np.sort(cv_idx), np.sort(test_idx)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = [
        {"train": cv_idx[tr].tolist(), "val": cv_idx[va].tolist()}
        for tr, va in skf.split(cv_idx, labels[cv_idx])
    ]
    splits = {
        "seed": SEED, "classes": CLASSES, "paths": paths, "labels": labels.tolist(),
        "test": test_idx.tolist(), "cv": cv_idx.tolist(), "folds": folds,
    }
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    SPLITS_PATH.write_text(json.dumps(splits))
    log.info("Splits: %d CV images (5 folds), %d test images", len(cv_idx), len(test_idx))
    return splits


def load_splits() -> dict:
    return json.loads(SPLITS_PATH.read_text())


def load_dataset(size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """uint8 images (N, 3, size, size) and labels, both already on `device`."""
    data = torch.load(build_cache(size), weights_only=False)
    return data["x"].to(device), data["y"].to(device), data["paths"]


# --------------------------------------------------------------------------------------------------------------------
# Augmentation (batched, on the device - no CPU bottleneck, no worker processes)
# --------------------------------------------------------------------------------------------------------------------

AUG_LEVELS = ("none", "flip", "full")


def _rand(n: int, gen: torch.Generator, device, low: float = 0.0, high: float = 1.0) -> torch.Tensor:
    return (torch.rand(n, generator=gen) * (high - low) + low).to(device)


def augment(x: torch.Tensor, level: str, gen: torch.Generator) -> torch.Tensor:
    """x: float images in [0, 1], (B, 3, H, W).

    flip: random horizontal flip.
    full: flip + random zoom (crop 75-100 % of the side) with shift + rotation (+-15 deg) + brightness / contrast /
          saturation jitter (+-20 %).
    """
    if level == "none":
        return x
    b, dev = x.shape[0], x.device
    flip = _rand(b, gen, dev) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    if level == "flip":
        return x

    scale = _rand(b, gen, dev, 0.75, 1.0)
    angle = _rand(b, gen, dev, -15.0, 15.0) * torch.pi / 180
    tx = _rand(b, gen, dev, -1, 1) * (1 - scale)
    ty = _rand(b, gen, dev, -1, 1) * (1 - scale)
    cos, sin = torch.cos(angle) * scale, torch.sin(angle) * scale
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

    gray_w = torch.tensor([0.299, 0.587, 0.114], device=dev).view(1, 3, 1, 1)
    x = x * _rand(b, gen, dev, 0.8, 1.2).view(b, 1, 1, 1)                                   # brightness
    mean = (x * gray_w).sum(1, keepdim=True).mean((2, 3), keepdim=True)
    x = (x - mean) * _rand(b, gen, dev, 0.8, 1.2).view(b, 1, 1, 1) + mean                    # contrast
    gray = (x * gray_w).sum(1, keepdim=True)
    x = gray + (x - gray) * _rand(b, gen, dev, 0.8, 1.2).view(b, 1, 1, 1)                    # saturation
    return x.clamp(0, 1)


def normalize(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def to_input(x_uint8: torch.Tensor, aug: str = "none", gen: torch.Generator | None = None) -> torch.Tensor:
    x = x_uint8.float() / 255.0
    if aug != "none":
        x = augment(x, aug, gen)
    return normalize(x)


# --------------------------------------------------------------------------------------------------------------------
# Experiment configuration and model
# --------------------------------------------------------------------------------------------------------------------

@dataclass
class Config:
    """One experiment. The defaults are the BASELINE of the staged grid search (see configs.py)."""

    exp_id: str = "BASE"
    stage: str = "BASE"
    description: str = "baseline"
    arch: str = "custom"                 # "custom" or a torchvision model name (bonus)
    # architecture
    n_conv: int = 3                      # 0..6 conv blocks
    pool: bool = True                    # MaxPool2d(2) after each conv block (while the map is >= 8 px)
    batchnorm: bool = True
    activation: str = "relu"
    hidden: tuple = (256,)               # widths of the hidden dense layers (1..3 layers)
    dropout: float = 0.3                 # after every hidden dense layer
    rnn: str = "none"                    # none / gru / lstm: feature-map rows read as a sequence
    # training
    lr: float = 1e-3
    l1: float = 0.0                      # lambda_1 * sum |w|  (weights only, added to the loss)
    l2: float = 0.0                      # weight decay (weights only)
    optimizer: str = "adam"              # adam (L2 = classic coupled L2) or adamw (bonus)
    aug: str = "full"
    img_size: int = 64
    batch_size: int = 64
    max_epochs: int = 60
    patience: int = 8                    # early stopping on the validation loss
    amp: bool = False                    # mixed precision (bonus only)
    save_all_folds: bool = False         # keep every fold's weights (needed for the fold ensemble on the test set)

    def __post_init__(self):
        self.hidden = tuple(self.hidden)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["hidden"] = list(self.hidden)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def model_key(self) -> tuple:
        """Everything except names - two configs with the same key are the same experiment."""
        d = self.to_dict()
        for k in ("exp_id", "stage", "description", "save_all_folds"):
            d.pop(k)
        d["hidden"] = tuple(d["hidden"])
        return tuple(sorted(d.items()))


ACTIVATIONS = {
    "relu": nn.ReLU,
    "leaky_relu": lambda: nn.LeakyReLU(0.1),
    "elu": nn.ELU,
    "gelu": nn.GELU,
    "tanh": nn.Tanh,
    "sigmoid": nn.Sigmoid,
}


class RowRNN(nn.Module):
    """Reads a feature map (B, C, H, W) row by row: a sequence of H vectors of size C*W -> GRU/LSTM -> last state."""

    def __init__(self, kind: str, in_features: int, hidden: int = RNN_HIDDEN):
        super().__init__()
        cls = {"gru": nn.GRU, "lstm": nn.LSTM}[kind]
        self.rnn = cls(in_features, hidden, batch_first=True)

    def forward(self, x):
        b, c, h, w = x.shape
        seq = x.permute(0, 2, 1, 3).reshape(b, h, c * w)
        out, _ = self.rnn(seq)
        return out[:, -1]


class FlowerNet(nn.Module):
    """[conv block] x n_conv -> [row RNN] -> flatten -> [dense -> (BN) -> act -> dropout] x n_hidden -> linear(5)."""

    def __init__(self, cfg: Config):
        super().__init__()
        act = ACTIVATIONS[cfg.activation]
        layers, c_in, size = [], 3, cfg.img_size
        for i in range(cfg.n_conv):
            c_out = CONV_FILTERS[i]
            layers.append(nn.Conv2d(c_in, c_out, 3, padding=1, bias=not cfg.batchnorm))
            if cfg.batchnorm:
                layers.append(nn.BatchNorm2d(c_out))
            layers.append(act())
            if cfg.pool and size >= 8:
                layers.append(nn.MaxPool2d(2))
                size //= 2
            c_in = c_out
        self.features = nn.Sequential(*layers)
        self.rnn = RowRNN(cfg.rnn, c_in * size) if cfg.rnn != "none" else None
        in_features = RNN_HIDDEN if self.rnn else c_in * size * size

        head = []
        for width in cfg.hidden:
            head.append(nn.Linear(in_features, width, bias=not cfg.batchnorm))
            if cfg.batchnorm:
                head.append(nn.BatchNorm1d(width))
            head += [act(), nn.Dropout(cfg.dropout)]
            in_features = width
        head.append(nn.Linear(in_features, N_CLASSES))
        self.classifier = nn.Sequential(*head)

    def forward(self, x):
        x = self.features(x)
        x = self.rnn(x) if self.rnn else x.flatten(1)
        return self.classifier(x)


def build_model(cfg: Config) -> nn.Module:
    if cfg.arch == "custom":
        return FlowerNet(cfg)
    # Bonus: ImageNet-pretrained torchvision model, last layer replaced by a 5-class one
    import torchvision.models as tvm

    model = tvm.get_model(cfg.arch, weights="DEFAULT")
    if cfg.arch.startswith("convnext"):
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, N_CLASSES)
    elif cfg.arch.startswith(("efficientnet", "mobilenet")):
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, N_CLASSES)
    elif hasattr(model, "fc"):
        model.fc = nn.Linear(model.fc.in_features, N_CLASSES)
    else:
        raise ValueError(f"Do not know how to replace the head of {cfg.arch}")
    return model


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def shape_trace(model: nn.Module, img_size: int, device="cpu") -> list[tuple[str, str, tuple, int]]:
    """(name, layer type, output shape, #params) for every leaf module, via forward hooks."""
    rows, hooks = [], []
    rnn_names = [n for n, m in model.named_modules() if isinstance(m, RowRNN)]
    for name, module in model.named_modules():
        if len(list(module.children())) == 0 or isinstance(module, RowRNN):
            if any(name.startswith(r + ".") for r in rnn_names):
                continue   # the GRU/LSTM inside RowRNN is reported by its wrapper (whose output is the last state)

            def hook(mod, inp, out, name=name):
                out = out[0] if isinstance(out, tuple) else out
                rows.append((name, type(mod).__name__, tuple(out.shape), sum(p.numel() for p in mod.parameters())))

            hooks.append(module.register_forward_hook(hook))
    model.eval().to(device)
    with torch.no_grad():
        model(torch.zeros(1, 3, img_size, img_size, device=device))
    for h in hooks:
        h.remove()
    return rows


# --------------------------------------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------------------------------------

def _decay_params(model: nn.Module) -> tuple[list, list]:
    """Weights (conv / linear / rnn matrices) get L1/L2; biases and BatchNorm parameters do not."""
    decay, no_decay = [], []
    for p in model.parameters():
        (decay if p.ndim > 1 else no_decay).append(p)
    return decay, no_decay


@torch.no_grad()
def predict_logits(model, x, idx, device, cfg: Config, batch_size: int = 256) -> torch.Tensor:
    model.eval()
    out = []
    for i in range(0, len(idx), batch_size):
        b = idx[i:i + batch_size]
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=cfg.amp and device.type == "cuda"):
            out.append(model(to_input(x[b])).float())
    return torch.cat(out)


def _scores(logits: torch.Tensor, y: torch.Tensor) -> tuple[float, float, float]:
    loss = F.cross_entropy(logits, y).item()
    pred = logits.argmax(1).cpu().numpy()
    true = y.cpu().numpy()
    return loss, f1_score(true, pred, average="macro"), accuracy_score(true, pred)


def train_model(
    cfg: Config, x: torch.Tensor, y: torch.Tensor, train_idx, val_idx, device: torch.device, seed: int,
    fixed_epochs: int | None = None, eval_train: bool = True, log_every: int = 0,
) -> dict:
    """Train one model.

    - Early stopping on the validation loss (patience cfg.patience, best weights restored), unless `fixed_epochs` is
      given (then exactly that many epochs, val_idx may be None - used for the final model and the CPU/GPU benchmark).
    - Every epoch: running train loss (with augmentation + dropout), and in eval mode train loss / macro-F1 (if
      eval_train) and validation loss / macro-F1 / accuracy.
    - Timings: train phase and whole epoch, measured with device synchronisation.
    """
    set_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = build_model(cfg).to(device)
    decay, no_decay = _decay_params(model)
    opt_cls = torch.optim.AdamW if cfg.optimizer == "adamw" else torch.optim.Adam
    opt = opt_cls([{"params": decay, "weight_decay": cfg.l2}, {"params": no_decay, "weight_decay": 0.0}], lr=cfg.lr)
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    train_idx = torch.as_tensor(train_idx, device=device)
    val_idx = torch.as_tensor(val_idx, device=device) if val_idx is not None else None
    n_epochs = fixed_epochs or cfg.max_epochs
    hist = {k: [] for k in ("train_loss_running", "train_loss", "train_f1", "val_loss", "val_f1", "val_acc",
                            "epoch_time", "train_time")}
    best_loss, best_epoch, best_state, bad = float("inf"), 0, None, 0
    stopped_reason = "max_epochs"

    for epoch in range(1, n_epochs + 1):
        sync(device)
        t0 = time.perf_counter()
        model.train()
        perm = train_idx[torch.randperm(len(train_idx), generator=gen).to(device)]
        n_batches = len(perm) // cfg.batch_size            # drop_last: BatchNorm needs > 1 sample per batch
        run_loss = 0.0
        for i in range(n_batches):
            b = perm[i * cfg.batch_size:(i + 1) * cfg.batch_size]
            inp = to_input(x[b], cfg.aug, gen)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = F.cross_entropy(model(inp), y[b])
            total = loss
            if cfg.l1 > 0:
                total = total + cfg.l1 * sum(p.abs().sum() for p in decay)
            opt.zero_grad(set_to_none=True)
            scaler.scale(total).backward()
            scaler.step(opt)
            scaler.update()
            run_loss += loss.detach()
        sync(device)
        t_train = time.perf_counter() - t0
        run_loss = (run_loss / max(n_batches, 1)).item()

        if eval_train:
            tl, tf, _ = _scores(predict_logits(model, x, train_idx, device, cfg), y[train_idx])
        else:
            tl, tf = float("nan"), float("nan")
        if val_idx is not None:
            vl, vf, va = _scores(predict_logits(model, x, val_idx, device, cfg), y[val_idx])
        else:
            vl, vf, va = float("nan"), float("nan"), float("nan")
        sync(device)
        for k, v in zip(hist, (run_loss, tl, tf, vl, vf, va, time.perf_counter() - t0, t_train)):
            hist[k].append(v)
        if log_every and epoch % log_every == 0:
            log.info("      epoch %3d  train %.3f  val %.3f  val F1 %.3f  (%.1fs)", epoch, tl, vl, vf, hist["epoch_time"][-1])

        if not np.isfinite(run_loss):
            stopped_reason = "diverged (NaN loss)"
            break
        if fixed_epochs is None:
            if vl < best_loss - 1e-4:
                best_loss, best_epoch, bad = vl, epoch, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= cfg.patience:
                    stopped_reason = "early_stopping"
                    break

    if fixed_epochs is None and best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = len(hist["val_loss"])

    result = {"model": model, "history": hist, "best_epoch": best_epoch, "epochs_run": len(hist["val_loss"]),
              "stopped": stopped_reason, "train_time_s": float(sum(hist["train_time"])),
              "total_time_s": float(sum(hist["epoch_time"]))}
    if val_idx is not None:
        logits = predict_logits(model, x, val_idx, device, cfg)
        result["val_prob"] = torch.softmax(logits, 1).cpu().numpy()
        result["val_loss"], result["val_f1"], result["val_acc"] = _scores(logits, y[val_idx])
    return result


def model_size_mb(model: nn.Module, path: Path) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    return path.stat().st_size / 1024**2


def run_experiment(cfg: Config, x, y, splits: dict, device: torch.device, results_dir: Path, models_dir: Path,
                   folds: list[int] | None = None) -> dict:
    """5-fold CV of one config. Writes results_dir/runs/<exp_id>/{summary.json, history.json, oof_*.npy, *.png}."""
    out = results_dir / "runs" / cfg.exp_id
    out.mkdir(parents=True, exist_ok=True)
    folds = list(range(N_FOLDS)) if folds is None else folds
    n_total = len(splits["paths"])
    oof_pred = np.full(n_total, -1, dtype=np.int64)
    oof_prob = np.full((n_total, N_CLASSES), np.nan, dtype=np.float32)
    histories, fold_rows = [], []
    size_mb, n_params = None, None

    for k in folds:
        tr, va = splits["folds"][k]["train"], splits["folds"][k]["val"]
        res = train_model(cfg, x, y, tr, va, device, seed=SEED + k)
        model = res.pop("model")
        n_params = count_params(model)
        oof_prob[va] = res["val_prob"]
        oof_pred[va] = res["val_prob"].argmax(1)
        histories.append(res["history"])
        if k == folds[0] or (cfg.save_all_folds and n_params <= MAX_PARAMS_ALL_FOLDS):
            mb = model_size_mb(model, models_dir / cfg.exp_id / f"fold{k}.pt")
            size_mb = size_mb or mb
        fold_rows.append({k2: res[k2] for k2 in ("val_f1", "val_acc", "val_loss", "best_epoch", "epochs_run",
                                                  "stopped", "train_time_s", "total_time_s")})
        log.info("    fold %d: val macro-F1 %.4f  acc %.4f  best epoch %d/%d (%s)  %.0fs",
                 k, res["val_f1"], res["val_acc"], res["best_epoch"], res["epochs_run"], res["stopped"],
                 res["total_time_s"])
        del model, res
        if device.type == "cuda":
            torch.cuda.empty_cache()

    mask = oof_pred >= 0
    true = np.array(splits["labels"])[mask]
    f1s = [r["val_f1"] for r in fold_rows]
    epochs = sum(r["epochs_run"] for r in fold_rows)
    summary = {
        "config": cfg.to_dict(),
        "cv_f1_mean": float(np.mean(f1s)), "cv_f1_std": float(np.std(f1s)),
        "cv_acc_mean": float(np.mean([r["val_acc"] for r in fold_rows])),
        "cv_val_loss_mean": float(np.mean([r["val_loss"] for r in fold_rows])),
        "oof_f1": float(f1_score(true, oof_pred[mask], average="macro")),
        "oof_acc": float(accuracy_score(true, oof_pred[mask])),
        "best_epoch_mean": float(np.mean([r["best_epoch"] for r in fold_rows])),
        "epochs_run_mean": float(np.mean([r["epochs_run"] for r in fold_rows])),
        "train_time_total_s": float(sum(r["train_time_s"] for r in fold_rows)),
        "time_total_s": float(sum(r["total_time_s"] for r in fold_rows)),
        "train_time_per_epoch_s": float(sum(r["train_time_s"] for r in fold_rows) / max(epochs, 1)),
        "n_params": n_params, "size_mb": size_mb, "n_folds": len(folds),
        "device": str(device), "hardware": hardware_info().get("gpu" if device.type != "cpu" else "cpu"),
        "folds": fold_rows,
    }
    np.save(out / "oof_pred.npy", oof_pred)
    np.save(out / "oof_prob.npy", oof_prob.astype(np.float16))
    (out / "history.json").write_text(json.dumps(histories))
    cm = confusion_matrix(true, oof_pred[mask], labels=range(N_CLASSES))
    summary["confusion_matrix"] = cm.tolist()
    plot_curves(histories, [r["best_epoch"] for r in fold_rows], f"{cfg.exp_id}: {cfg.description}", out / "curves.png")
    plot_confusion(cm, f"{cfg.exp_id}: OOF confusion matrix (macro-F1 {summary['oof_f1']:.3f})", out / "confusion_matrix.png")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))   # written last = "experiment finished"
    return summary


# --------------------------------------------------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------------------------------------------------

def plot_curves(histories: list[dict], best_epochs: list[int], title: str, path: Path | None = None):
    """Train / validation loss and macro-F1 per epoch: thin line per fold, bold mean (over the epochs all folds ran)."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, metric, label in ((axes[0], "loss", "Cross-entropy loss"), (axes[1], "f1", "Macro-F1")):
        for split, color in (("train", "tab:blue"), ("val", "tab:orange")):
            curves = [h[f"{split}_{metric}"] for h in histories]
            if all(np.isnan(c).all() for c in curves):
                continue
            for c, be in zip(curves, best_epochs):
                ax.plot(range(1, len(c) + 1), c, color=color, alpha=0.25, lw=1)
                if split == "val" and 0 < be <= len(c):
                    ax.plot(be, c[be - 1], "o", color=color, ms=4, alpha=0.8)
            n = min(len(c) for c in curves)
            ax.plot(range(1, n + 1), np.mean([c[:n] for c in curves], 0), color=color, lw=2.2, label=split)
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
        ax.legend(title="bold = mean of folds,\ndots = early-stop epoch" if metric == "loss" else None, fontsize=8,
                  title_fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=90)
        plt.close(fig)
    return fig


def plot_confusion(cm: np.ndarray, title: str, path: Path | None = None):
    """Counts (left) and row-normalised = recall per class (right)."""
    import matplotlib.pyplot as plt

    cm = np.asarray(cm)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, mat, fmt, sub in ((axes[0], cm, "d", "counts"), (axes[1], norm, ".2f", "row-normalised (recall)")):
        ax.imshow(mat, cmap="Blues")
        for i in range(N_CLASSES):
            for j in range(N_CLASSES):
                ax.text(j, i, format(mat[i, j], fmt), ha="center", va="center",
                        color="white" if mat[i, j] > mat.max() * 0.6 else "black", fontsize=9)
        ax.set_xticks(range(N_CLASSES), CLASSES, rotation=30)
        ax.set_yticks(range(N_CLASSES), CLASSES)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(sub, fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=90)
        plt.close(fig)
    return fig


# --------------------------------------------------------------------------------------------------------------------
# Result tables
# --------------------------------------------------------------------------------------------------------------------

def load_summaries(results_dir: Path = RESULTS_DIR) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((results_dir / "runs").glob("*/summary.json"))]


def experiments_table(results_dir: Path = RESULTS_DIR):
    """One row per finished experiment (config + metrics), also written to results/experiments.csv."""
    import pandas as pd

    rows = []
    for s in load_summaries(results_dir):
        row = {k: v for k, v in s["config"].items()}
        row["hidden"] = "-".join(map(str, row["hidden"]))
        row.update({k: v for k, v in s.items() if k not in ("config", "folds", "confusion_matrix")})
        rows.append(row)
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values("cv_f1_mean", ascending=False)
        df.to_csv(results_dir / "experiments.csv", index=False)
    return df
