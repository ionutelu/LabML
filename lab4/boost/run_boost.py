"""Lab 4 bonus boost: push the test macro-F1 of both model families, on the SAME folds and test set as lab4/.

Two tracks, so the result counts whatever the instructor decides about pretrained models:

    scratch     models trained from scratch (our own architectures, no pretrained weights)
    pretrained  ImageNet-pretrained torchvision backbones, fine-tuned

What is new compared with lab4/run_all.py (lab4/common.py is reused, not changed):
    - training recipe: AdamW + linear warm-up + cosine learning-rate decay, label smoothing 0.1,
      MixUp / CutMix on half of the batches (scratch track), mixed precision
    - ResFlowerNet: our own residual CNN with global average pooling (scratch track)
    - larger pretrained backbones: ConvNeXt-Small, EfficientNetV2-S
    - test-time augmentation (TTA): softmax averaged over the image and its horizontal mirror
    - ensembles across architectures, chosen ONLY by the out-of-fold (CV) macro-F1, then evaluated once on the test set

The lab4 results are reused as references: I_combined_128_long (best own model) and X_convnext_tiny_224 (bonus model).
Their fold weights must be in lab4/models/ (they are, on the machine that ran lab4).

    python lab4/boost/run_boost.py                 # everything, resumable
    python lab4/boost/run_boost.py --steps test ensemble
    python lab4/boost/run_boost.py --smoke         # quick check (2 folds, 2 epochs, 64 px, separate folders)

Steps: scratch, pretrained (5-fold CV each) -> test (fold ensembles + TTA on the hold-out test set)
       -> ensemble (all member combinations per track, picked by OOF macro-F1)
       -> report (experiments.csv, model summaries, test reports, analysis chart: the same outputs as lab4;
          also fills them in for runs that finished before these outputs existed, without retraining).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
import traceback
import warnings
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

BOOST_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BOOST_DIR.parent))
import common as C  # noqa: E402

# GradScaler skips the optimizer step of the very first fp16 batch (overflow check), which triggers this harmless warning
warnings.filterwarnings("ignore", message="Detected call of `lr_scheduler.step\\(\\)` before")

STEPS = ["scratch", "pretrained", "test", "ensemble", "report"]
REFERENCES = {"scratch": "I_combined_128_long", "pretrained": "X_convnext_tiny_224"}   # lab4 results


# ----------------------------------------------------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------------------------------------------------

@dataclass
class BoostConfig:
    exp_id: str
    track: str                       # scratch / pretrained
    description: str
    arch: str                        # resflownet / flowernet (lab4 best architecture) / torchvision model name
    img_size: int
    epochs: int                      # length of the cosine schedule (= max epochs)
    patience: int                    # early stopping on the validation loss, best weights restored
    lr: float
    weight_decay: float              # AdamW (decoupled), weights only
    batch_size: int = 64
    warmup_epochs: int = 3
    label_smoothing: float = 0.1
    mix_prob: float = 0.0            # share of batches that get MixUp (alpha 0.2) or CutMix (alpha 1.0), 50 / 50
    aug: str = "full"                # lab4 GPU augmentation: flip + zoom / shift / rotation + colour jitter
    amp: bool = True
    widths: tuple = (64, 128, 256, 384)   # ResFlowerNet stages
    depths: tuple = (1, 2, 2, 2)
    dropout: float = 0.3                  # ResFlowerNet, before the last layer

    def to_dict(self) -> dict:
        d = asdict(self)
        d["widths"], d["depths"] = list(self.widths), list(self.depths)
        return d


SCRATCH = [
    BoostConfig("S_flowernet_recipe_128", "scratch",
                "lab4 best architecture (I_combined_128_long) with the new recipe: AdamW + cosine + label smoothing "
                "+ MixUp/CutMix, 128 px",
                "flowernet", 128, epochs=100, patience=25, lr=2e-3, weight_decay=0.05, mix_prob=0.5),
    BoostConfig("S_resflownet_160", "scratch",
                "ResFlowerNet: own residual CNN (stem + 4 stages of residual blocks + global average pooling), "
                "same recipe, 160 px",
                "resflownet", 160, epochs=100, patience=25, lr=2e-3, weight_decay=0.05, mix_prob=0.5),
    BoostConfig("S_resflownet_large_192", "scratch",
                "ResFlowerNet-L: wider and deeper (64-128-256-512 channels, 2-2-3-2 blocks, 12.3M params), "
                "same recipe, 192 px",
                "resflownet", 192, epochs=100, patience=25, lr=2e-3, weight_decay=0.05, mix_prob=0.5,
                widths=(64, 128, 256, 512), depths=(2, 2, 3, 2)),
]

PRETRAINED = [
    BoostConfig("P_convnext_small_224", "pretrained", "ImageNet-pretrained ConvNeXt-Small, fine-tuned, 224 px",
                "convnext_small", 224, epochs=12, patience=4, lr=1e-4, weight_decay=0.05, batch_size=32,
                warmup_epochs=1),
    BoostConfig("P_effnetv2_s_224", "pretrained", "ImageNet-pretrained EfficientNetV2-S, fine-tuned, 224 px",
                "efficientnet_v2_s", 224, epochs=12, patience=4, lr=3e-4, weight_decay=0.01, batch_size=32,
                warmup_epochs=1),
    BoostConfig("P_convnext_base_224", "pretrained", "ImageNet-pretrained ConvNeXt-Base, fine-tuned, 224 px",
                "convnext_base", 224, epochs=12, patience=4, lr=8e-5, weight_decay=0.05, batch_size=24,
                warmup_epochs=1),
]

ALL = {c.exp_id: c for c in SCRATCH + PRETRAINED}


# ----------------------------------------------------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------------------------------------------------

class ResBlock(nn.Module):
    """conv3x3 (stride) -> BN -> LeakyReLU -> conv3x3 -> BN, plus shortcut (avg-pool + 1x1 conv when the shape changes)."""

    def __init__(self, c_in: int, c_out: int, stride: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False), nn.BatchNorm2d(c_out), nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False), nn.BatchNorm2d(c_out),
        )
        nn.init.zeros_(self.body[-1].weight)          # every block starts as identity -> stable training from scratch
        if stride == 1 and c_in == c_out:
            self.short = nn.Identity()
        else:
            self.short = nn.Sequential(nn.AvgPool2d(stride) if stride > 1 else nn.Identity(),
                                       nn.Conv2d(c_in, c_out, 1, bias=False), nn.BatchNorm2d(c_out))
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x):
        return self.act(self.body(x) + self.short(x))


class ResFlowerNet(nn.Module):
    """Stem (2 conv, stride 2) -> 4 stages of residual blocks (stride 2 at each new stage) -> global average pooling
    -> dropout -> linear(5). Global average pooling instead of flatten: far fewer dense parameters, no fixed input size."""

    def __init__(self, widths=(64, 128, 256, 384), depths=(1, 2, 2, 2), dropout=0.3):
        super().__init__()
        layers = [nn.Conv2d(3, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), nn.LeakyReLU(0.1, inplace=True),
                  nn.Conv2d(32, 32, 3, 1, 1, bias=False), nn.BatchNorm2d(32), nn.LeakyReLU(0.1, inplace=True)]
        c = 32
        for i, (w, d) in enumerate(zip(widths, depths)):
            for j in range(d):
                layers.append(ResBlock(c, w, 2 if (j == 0 and i > 0) else 1))
                c = w
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(c, C.N_CLASSES))

    def forward(self, x):
        return self.head(self.features(x))


def lab4_config(exp_id: str) -> C.Config:
    return C.Config.from_dict(json.loads((C.RESULTS_DIR / "runs" / exp_id / "summary.json").read_text())["config"])


def build(cfg: BoostConfig) -> nn.Module:
    if cfg.arch == "resflownet":
        return ResFlowerNet(cfg.widths, cfg.depths, cfg.dropout)
    if cfg.arch == "flowernet":
        return C.build_model(replace(lab4_config(REFERENCES["scratch"]), img_size=cfg.img_size))
    return C.build_model(C.Config(arch=cfg.arch, img_size=cfg.img_size))


# ----------------------------------------------------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------------------------------------------------

@torch.no_grad()
def predict_prob(model, x, idx, amp: bool, tta: bool, batch_size: int = 128) -> torch.Tensor:
    """Softmax probabilities; with TTA the average over the image and its horizontal mirror."""
    model.eval()
    out = []
    for i in range(0, len(idx), batch_size):
        inp = C.to_input(x[idx[i:i + batch_size]])
        with torch.autocast(device_type=inp.device.type, dtype=torch.float16, enabled=amp and inp.is_cuda):
            p = torch.softmax(model(inp).float(), 1)
            if tta:
                p = (p + torch.softmax(model(inp.flip(3)).float(), 1)) / 2
        out.append(p)
    return torch.cat(out)


def scores(prob: torch.Tensor, y: torch.Tensor) -> tuple[float, float, float]:
    loss = F.nll_loss(torch.log(prob.clamp_min(1e-8)), y).item()
    pred, true = prob.argmax(1).cpu().numpy(), y.cpu().numpy()
    return loss, f1_score(true, pred, average="macro"), accuracy_score(true, pred)


def mix(inp, yb, cfg: BoostConfig, rng: np.random.Generator):
    """MixUp or CutMix on a share cfg.mix_prob of the batches. Returns inputs, both label sets and the weight of the first."""
    if cfg.mix_prob <= 0 or rng.random() >= cfg.mix_prob:
        return inp, yb, yb, 1.0
    perm = torch.from_numpy(rng.permutation(len(yb))).to(inp.device)
    if rng.random() < 0.5:                                    # MixUp: blend two whole images
        lam = float(rng.beta(0.2, 0.2))
        return lam * inp + (1 - lam) * inp[perm], yb, yb[perm], lam
    lam = float(rng.beta(1.0, 1.0))                           # CutMix: paste a rectangle of another image
    h, w = inp.shape[2:]
    rh, rw = int(h * math.sqrt(1 - lam)), int(w * math.sqrt(1 - lam))
    cy, cx = int(rng.integers(h)), int(rng.integers(w))
    y0, y1, x0, x1 = max(cy - rh // 2, 0), min(cy + rh // 2, h), max(cx - rw // 2, 0), min(cx + rw // 2, w)
    inp = inp.clone()
    inp[:, :, y0:y1, x0:x1] = inp[perm][:, :, y0:y1, x0:x1]
    return inp, yb, yb[perm], 1 - (y1 - y0) * (x1 - x0) / (h * w)


def train_fold(cfg: BoostConfig, x, y, train_idx, val_idx, device, seed: int) -> dict:
    C.set_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build(cfg).to(device)
    decay, no_decay = C._decay_params(model)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=cfg.lr)
    train_idx = torch.as_tensor(train_idx, device=device)
    val_idx = torch.as_tensor(val_idx, device=device)
    n_batches = len(train_idx) // cfg.batch_size
    total, warm = cfg.epochs * n_batches, max(cfg.warmup_epochs * n_batches, 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    hist = {k: [] for k in ("train_loss_running", "train_loss", "train_f1", "val_loss", "val_f1", "val_acc",
                            "epoch_time", "train_time", "lr")}
    best_loss, best_epoch, best_state, bad, stopped = float("inf"), 0, None, 0, "max_epochs"
    for epoch in range(1, cfg.epochs + 1):
        C.sync(device)
        t0 = time.perf_counter()
        model.train()
        perm = train_idx[torch.randperm(len(train_idx), generator=gen).to(device)]
        run_loss = 0.0
        for i in range(n_batches):
            b = perm[i * cfg.batch_size:(i + 1) * cfg.batch_size]
            inp, ya, yb, lam = mix(C.to_input(x[b], cfg.aug, gen), y[b], cfg, rng)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model(inp)
                loss = lam * F.cross_entropy(out, ya, label_smoothing=cfg.label_smoothing)
                if lam < 1:
                    loss = loss + (1 - lam) * F.cross_entropy(out, yb, label_smoothing=cfg.label_smoothing)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += loss.detach()
        C.sync(device)
        t_train = time.perf_counter() - t0
        run_loss = (run_loss / max(n_batches, 1)).item()
        tl, tf, _ = scores(predict_prob(model, x, train_idx, cfg.amp, tta=False), y[train_idx])
        vl, vf, va = scores(predict_prob(model, x, val_idx, cfg.amp, tta=False), y[val_idx])
        C.sync(device)
        for k, v in zip(hist, (run_loss, tl, tf, vl, vf, va, time.perf_counter() - t0, t_train,
                               opt.param_groups[0]["lr"])):
            hist[k].append(v)
        if not np.isfinite(run_loss):
            stopped = "diverged (NaN loss)"
            break
        if vl < best_loss - 1e-4:
            best_loss, best_epoch, bad = vl, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                stopped = "early_stopping"
                break
    if best_state is not None:
        model.load_state_dict(best_state)

    plain = predict_prob(model, x, val_idx, cfg.amp, tta=False)
    tta = predict_prob(model, x, val_idx, cfg.amp, tta=True)
    res = {"model": model, "history": hist, "best_epoch": best_epoch, "epochs_run": len(hist["val_loss"]),
           "stopped": stopped, "train_time_s": float(sum(hist["train_time"])),
           "total_time_s": float(sum(hist["epoch_time"])), "val_prob_tta": tta.cpu().numpy()}
    res["val_loss"], res["val_f1"], res["val_acc"] = scores(plain, y[val_idx])
    _, res["val_f1_tta"], res["val_acc_tta"] = scores(tta, y[val_idx])
    return res


# ----------------------------------------------------------------------------------------------------------------------
# Context / bookkeeping
# ----------------------------------------------------------------------------------------------------------------------

class Ctx:
    def __init__(self, args):
        self.smoke = args.smoke
        self.device = C.get_device(args.device)
        self.results = BOOST_DIR / ("results_smoke" if args.smoke else "results")
        self.models = BOOST_DIR / ("models_smoke" if args.smoke else "models")
        self.folds = [0, 1] if args.smoke else list(range(C.N_FOLDS))
        self.only = set(args.only or [])
        self._data: dict = {}

    def data(self, size: int):
        if size not in self._data:
            self._data.clear()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            self._data[size] = C.load_dataset(size, self.device)
        return self._data[size]

    def adapt(self, cfg: BoostConfig) -> BoostConfig:
        if not self.smoke:
            return cfg
        return replace(cfg, epochs=2, patience=2, warmup_epochs=1, img_size=min(cfg.img_size, 64))


def describe(cfg: BoostConfig) -> str:
    """Same format as lab4's results/final/own_model/model_summary.txt: config, torchinfo table (input / output shape
    and parameters per layer) and, for our own scratch models, the forward-hook trace of every layer. The pretrained
    backbones have hundreds of layers, so only their block structure (torchinfo depth 2) is listed."""
    model = build(cfg)
    lines = [f"Config: {json.dumps(cfg.to_dict())}", ""]
    try:
        from torchinfo import summary

        lines.append(str(summary(model, input_size=(1, 3, cfg.img_size, cfg.img_size), device="cpu", verbose=0,
                                 col_names=("input_size", "output_size", "num_params"),
                                 depth=4 if cfg.track == "scratch" else 2)))
    except Exception as e:  # noqa: BLE001
        lines.append(f"(torchinfo not available: {e})")
    if cfg.track == "scratch":
        lines += ["", "Forward-hook trace (layer, type, output shape, parameters):"]
        for name, kind, shape, n in C.shape_trace(model, cfg.img_size):
            lines.append(f"  {name:<28} {kind:<18} {str(shape):<22} {n:>12,}")
    lines.append(f"\nTotal parameters: {C.count_params(model):,}")
    return "\n".join(lines)


def complete_summary(summary: dict, oof_prob: np.ndarray, labels: np.ndarray) -> dict:
    """Adds the lab4 summary keys (cv_acc_mean, cv_val_loss_mean, oof_f1, oof_acc) so both tables have the same
    columns. In the boost the OOF predictions include TTA, so oof_f1 / oof_acc are the TTA values."""
    rows = summary["folds"]
    summary["cv_acc_mean"] = float(np.mean([r["val_acc"] for r in rows]))
    summary["cv_val_loss_mean"] = float(np.mean([r["val_loss"] for r in rows]))
    mask = ~np.isnan(oof_prob[:, 0])
    pred = oof_prob[mask].argmax(1)
    summary["oof_f1"] = float(f1_score(labels[mask], pred, average="macro"))
    summary["oof_acc"] = float(accuracy_score(labels[mask], pred))
    return summary


def oof_pred_from_prob(oof_prob: np.ndarray) -> np.ndarray:
    """lab4 format: predicted class per image, -1 for the images without an OOF prediction (the test set)."""
    pred = np.full(len(oof_prob), -1, dtype=np.int64)
    mask = ~np.isnan(oof_prob[:, 0])
    pred[mask] = oof_prob[mask].argmax(1)
    return pred


def run_experiment(ctx: Ctx, cfg: BoostConfig) -> dict:
    splits = C.load_splits()
    x, y, _ = ctx.data(cfg.img_size)
    out = ctx.results / "runs" / cfg.exp_id
    out.mkdir(parents=True, exist_ok=True)
    n = len(splits["paths"])
    oof_prob = np.full((n, C.N_CLASSES), np.nan, dtype=np.float32)
    histories, rows, size_mb, n_params = [], [], None, None
    for k in ctx.folds:
        fold = splits["folds"][k]
        res = train_fold(cfg, x, y, fold["train"], fold["val"], ctx.device, seed=C.SEED + k)
        model = res.pop("model")
        n_params = C.count_params(model)
        oof_prob[fold["val"]] = res["val_prob_tta"]
        histories.append(res["history"])
        mb = C.model_size_mb(model, ctx.models / cfg.exp_id / f"fold{k}.pt")
        size_mb = size_mb or mb
        rows.append({k2: res[k2] for k2 in ("val_f1", "val_acc", "val_f1_tta", "val_acc_tta", "val_loss",
                                            "best_epoch", "epochs_run", "stopped", "train_time_s", "total_time_s")})
        C.log.info("    fold %d: val macro-F1 %.4f (TTA %.4f)  best epoch %d/%d (%s)  %.0fs", k, res["val_f1"],
                   res["val_f1_tta"], res["best_epoch"], res["epochs_run"], res["stopped"], res["total_time_s"])
        del model, res
        if ctx.device.type == "cuda":
            torch.cuda.empty_cache()

    mask = ~np.isnan(oof_prob[:, 0])
    true = np.array(splits["labels"])[mask]
    pred = oof_prob[mask].argmax(1)
    epochs = sum(r["epochs_run"] for r in rows)
    summary = {
        "config": cfg.to_dict(),
        "cv_f1_mean": float(np.mean([r["val_f1"] for r in rows])),
        "cv_f1_std": float(np.std([r["val_f1"] for r in rows])),
        "cv_f1_tta_mean": float(np.mean([r["val_f1_tta"] for r in rows])),
        "oof_f1_tta": float(f1_score(true, pred, average="macro")),
        "oof_acc_tta": float(accuracy_score(true, pred)),
        "best_epoch_mean": float(np.mean([r["best_epoch"] for r in rows])),
        "epochs_run_mean": float(np.mean([r["epochs_run"] for r in rows])),
        "train_time_total_s": float(sum(r["train_time_s"] for r in rows)),
        "time_total_s": float(sum(r["total_time_s"] for r in rows)),
        "train_time_per_epoch_s": float(sum(r["train_time_s"] for r in rows) / max(epochs, 1)),
        "n_params": n_params, "size_mb": size_mb, "n_folds": len(ctx.folds), "device": str(ctx.device),
        "hardware": C.hardware_info().get("gpu" if ctx.device.type != "cpu" else "cpu"), "folds": rows,
    }
    complete_summary(summary, oof_prob, np.array(splits["labels"]))
    cm = confusion_matrix(true, pred, labels=range(C.N_CLASSES))
    summary["confusion_matrix"] = cm.tolist()
    np.save(out / "oof_prob.npy", oof_prob.astype(np.float16))
    np.save(out / "oof_pred.npy", oof_pred_from_prob(oof_prob))
    (out / "history.json").write_text(json.dumps(histories))
    C.plot_curves(histories, [r["best_epoch"] for r in rows], f"{cfg.exp_id}: {cfg.description[:110]}",
                  out / "curves.png")
    C.plot_confusion(cm, f"{cfg.exp_id}: OOF confusion matrix with TTA (macro-F1 {summary['oof_f1_tta']:.3f})",
                     out / "confusion_matrix.png")
    (out / "model_summary.txt").write_text(describe(cfg), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def run_track(ctx: Ctx, cfgs: list[BoostConfig], title: str):
    todo = [c for c in cfgs if (not ctx.only or c.exp_id in ctx.only)
            and not (ctx.results / "runs" / c.exp_id / "summary.json").exists()]
    C.log.info("== %s: %d experiments, %d to run ==", title, len(cfgs), len(todo))
    t0 = time.time()
    for i, cfg in enumerate(todo, 1):
        cfg = ctx.adapt(cfg)
        C.log.info("[%d/%d] %s  (%s)", i, len(todo), cfg.exp_id, cfg.description)
        try:
            s = run_experiment(ctx, cfg)
            C.log.info("  -> CV macro-F1 %.4f +- %.4f (TTA %.4f) | %s params | %.1f MB | %.0fs", s["cv_f1_mean"],
                       s["cv_f1_std"], s["cv_f1_tta_mean"], f"{s['n_params']:,}", s["size_mb"], s["time_total_s"])
        except Exception:  # noqa: BLE001 - one failing experiment must not stop the run
            C.log.error("  !! %s failed:\n%s", cfg.exp_id, traceback.format_exc())
            (ctx.results / "runs" / cfg.exp_id).mkdir(parents=True, exist_ok=True)
            (ctx.results / "runs" / cfg.exp_id / "error.txt").write_text(traceback.format_exc())
            if ctx.device.type == "cuda":
                torch.cuda.empty_cache()
        C.log.info("  elapsed %.1f min, estimated remaining %.1f min", (time.time() - t0) / 60,
                   (time.time() - t0) / i * (len(todo) - i) / 60)


def step_scratch(ctx: Ctx):
    run_track(ctx, SCRATCH, "Scratch track (no pretrained weights)")


def step_pretrained(ctx: Ctx):
    run_track(ctx, PRETRAINED, "Pretrained track (ImageNet backbones)")


# ----------------------------------------------------------------------------------------------------------------------
# Test set
# ----------------------------------------------------------------------------------------------------------------------

def members(ctx: Ctx) -> list[dict]:
    """Every model family that can enter the test / ensemble steps: the boost runs and the two lab4 references."""
    out = []
    for track, ref in REFERENCES.items():
        cfg = lab4_config(ref)
        out.append({"exp_id": ref, "track": track, "source": "lab4", "img_size": cfg.img_size, "amp": cfg.amp,
                    "builder": (lambda cfg=cfg: C.build_model(cfg)), "models_dir": C.MODELS_DIR,
                    "oof": C.RESULTS_DIR / "runs" / ref / "oof_prob.npy", "folds": list(range(C.N_FOLDS))})
    for cfg in SCRATCH + PRETRAINED:
        cfg = ctx.adapt(cfg)
        out.append({"exp_id": cfg.exp_id, "track": cfg.track, "source": "boost", "img_size": cfg.img_size,
                    "amp": cfg.amp, "builder": (lambda cfg=cfg: build(cfg)), "models_dir": ctx.models,
                    "oof": ctx.results / "runs" / cfg.exp_id / "oof_prob.npy", "folds": ctx.folds})
    return out


def plot_cm(true, pred, title, path):
    cm = confusion_matrix(true, pred, labels=range(C.N_CLASSES))
    C.plot_confusion(cm, title, path)
    return cm


def test_report(true, prob, cm) -> dict:
    """Per-class precision / recall / F1 and the confusion matrix, like lab4's results/final/*/summary.json."""
    return {"report_tta": classification_report(true, prob.argmax(1), target_names=C.CLASSES, output_dict=True),
            "confusion_matrix_tta": np.asarray(cm).tolist()}


def step_test(ctx: Ctx):
    """Each model family: softmax average of its fold models on the hold-out test set, with and without TTA."""
    splits = C.load_splits()
    test_idx = torch.as_tensor(splits["test"], device=ctx.device)
    true = np.array(splits["labels"])[splits["test"]]
    C.log.info("== Test set: fold ensembles, with and without TTA ==")
    for m in members(ctx):
        out = ctx.results / "test" / m["exp_id"]
        paths = [m["models_dir"] / m["exp_id"] / f"fold{k}.pt" for k in m["folds"]]
        if (out / "summary.json").exists() or not all(p.exists() for p in paths):
            if not (out / "summary.json").exists():
                C.log.warning("  %s: fold weights missing, skipped", m["exp_id"])
            continue
        x, y, _ = ctx.data(m["img_size"])
        plain, tta = 0, 0
        for p in paths:
            model = m["builder"]()
            model.load_state_dict(torch.load(p, map_location="cpu"))
            model.to(ctx.device)
            plain = plain + predict_prob(model, x, test_idx, m["amp"], tta=False).cpu().numpy()
            tta = tta + predict_prob(model, x, test_idx, m["amp"], tta=True).cpu().numpy()
            del model
        plain, tta = plain / len(paths), tta / len(paths)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "test_prob_tta.npy", tta.astype(np.float32))
        np.save(out / "test_prob_plain.npy", plain.astype(np.float32))
        res = {"exp_id": m["exp_id"], "track": m["track"], "source": m["source"], "n_models": len(paths)}
        for tag, prob in (("plain", plain), ("tta", tta)):
            pred = prob.argmax(1)
            res[f"test_f1_{tag}"] = float(f1_score(true, pred, average="macro"))
            res[f"test_acc_{tag}"] = float(accuracy_score(true, pred))
        cm = plot_cm(true, tta.argmax(1), f"{m['exp_id']}: test, {len(paths)} fold models + TTA "
                                          f"(macro-F1 {res['test_f1_tta']:.3f})", out / "test_cm_tta.png")
        res.update(test_report(true, tta, cm))
        (out / "summary.json").write_text(json.dumps(res, indent=1))
        C.log.info("  %-24s test macro-F1 %.4f  with TTA %.4f", m["exp_id"], res["test_f1_plain"], res["test_f1_tta"])
        if ctx.device.type == "cuda":
            torch.cuda.empty_cache()


# ----------------------------------------------------------------------------------------------------------------------
# Ensembles across architectures
# ----------------------------------------------------------------------------------------------------------------------

def step_ensemble(ctx: Ctx):
    """Per track: every combination of the available model families, averaged softmax. The submission is the
    combination with the best out-of-fold macro-F1 on the CV images - the test set plays no part in the choice."""
    splits = C.load_splits()
    labels, cv, test = np.array(splits["labels"]), np.array(splits["cv"]), np.array(splits["test"])
    rows, singles, chosen = [], [], {}
    for track in REFERENCES:
        avail = []
        for m in members(ctx):
            tp = ctx.results / "test" / m["exp_id"] / "test_prob_tta.npy"
            if m["track"] == track and m["oof"].exists() and tp.exists():
                avail.append({**m, "oof_prob": np.load(m["oof"]).astype(np.float32), "test_prob": np.load(tp)})
        for r in range(1, len(avail) + 1):
            for combo in itertools.combinations(avail, r):
                oof = np.mean([c["oof_prob"] for c in combo], 0)[cv]
                ok = ~np.isnan(oof).any(1)
                tprob = np.mean([c["test_prob"] for c in combo], 0)
                row = {"track": track, "members": " + ".join(c["exp_id"] for c in combo), "n_members": r,
                       "oof_images": int(ok.sum()),
                       "oof_f1": float(f1_score(labels[cv][ok], oof[ok].argmax(1), average="macro")),
                       "oof_acc": float(accuracy_score(labels[cv][ok], oof[ok].argmax(1))),
                       "test_f1": float(f1_score(labels[test], tprob.argmax(1), average="macro")),
                       "test_acc": float(accuracy_score(labels[test], tprob.argmax(1)))}
                rows.append(row)
                if r == 1:
                    singles.append(row)
        track_rows = [r for r in rows if r["track"] == track]
        if not track_rows:
            continue
        best = max(track_rows, key=lambda r: (r["oof_f1"], -r["n_members"]))
        combo = best["members"].split(" + ")
        tprob = np.mean([np.load(ctx.results / "test" / e / "test_prob_tta.npy") for e in combo], 0)
        out = ctx.results / "final" / track
        out.mkdir(parents=True, exist_ok=True)
        cm = plot_cm(labels[test], tprob.argmax(1), f"Submission ({track}): {best['members']}\n"
                                                   f"test macro-F1 {best['test_f1']:.4f}", out / "test_cm.png")
        np.save(out / "test_prob.npy", tprob.astype(np.float32))
        chosen[track] = {**best, "chosen_by": "highest out-of-fold macro-F1 on the 3119 CV images",
                         "confusion_matrix": cm.tolist(),
                         "report": classification_report(labels[test], tprob.argmax(1), target_names=C.CLASSES,
                                                         output_dict=True)}
        (out / "summary.json").write_text(json.dumps(chosen[track], indent=1))
        C.log.info("  SUBMISSION %-10s %s | OOF macro-F1 %.4f | TEST macro-F1 %.4f acc %.4f", track,
                   best["members"], best["oof_f1"], best["test_f1"], best["test_acc"])
    df = pd.DataFrame(rows).sort_values(["track", "oof_f1"], ascending=[True, False])
    df.to_csv(ctx.results / "ensembles.csv", index=False)
    C.log.info("Wrote %d combinations to %s", len(df), (ctx.results / "ensembles.csv").name)
    (ctx.results / "submission.json").write_text(json.dumps(
        {t: {k: v for k, v in c.items() if k not in ("report",)} for t, c in chosen.items()}, indent=1))


# ----------------------------------------------------------------------------------------------------------------------
# Report: the same tables and files as lab4 (and back-filling them for runs made before they existed)
# ----------------------------------------------------------------------------------------------------------------------

def step_report(ctx: Ctx):
    splits = C.load_splits()
    labels = np.array(splits["labels"])
    C.log.info("== Report: per-run files, test reports, experiments.csv, analysis ==")

    rows = []
    for cfg in SCRATCH + PRETRAINED:
        cfg = ctx.adapt(cfg)
        out = ctx.results / "runs" / cfg.exp_id
        if not (out / "summary.json").exists():
            continue
        summary = json.loads((out / "summary.json").read_text())
        oof_prob = np.load(out / "oof_prob.npy").astype(np.float32)
        if "oof_f1" not in summary:
            complete_summary(summary, oof_prob, labels)
            (out / "summary.json").write_text(json.dumps(summary, indent=1))
        if not (out / "oof_pred.npy").exists():
            np.save(out / "oof_pred.npy", oof_pred_from_prob(oof_prob))
        ms = out / "model_summary.txt"
        if not ms.exists() or not ms.read_text(encoding="utf-8").startswith("Config:"):   # old format: rewrite
            ms.write_text(describe(cfg), encoding="utf-8")

        row = {k: ("-".join(map(str, v)) if isinstance(v, list) else v) for k, v in summary["config"].items()}
        row.update({k: v for k, v in summary.items() if k not in ("config", "folds", "confusion_matrix")})
        test = ctx.results / "test" / cfg.exp_id / "summary.json"
        if test.exists():
            t = json.loads(test.read_text())
            row.update({k: t[k] for k in ("test_f1_plain", "test_acc_plain", "test_f1_tta", "test_acc_tta")})
        rows.append(row)

    # test summaries: per-class report + confusion matrix (lab4 format), from the saved TTA probabilities
    true = labels[splits["test"]]
    for path in sorted((ctx.results / "test").glob("*/summary.json")):
        t = json.loads(path.read_text())
        if "report_tta" not in t:
            prob = np.load(path.parent / "test_prob_tta.npy")
            t.update(test_report(true, prob, confusion_matrix(true, prob.argmax(1), labels=range(C.N_CLASSES))))
            path.write_text(json.dumps(t, indent=1))

    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(["track", "cv_f1_mean"], ascending=[False, False])
        df.to_csv(ctx.results / "experiments.csv", index=False)
        C.log.info("  experiments.csv: %d experiments", len(df))
        analysis(ctx, df, splits)


def analysis(ctx: Ctx, df: pd.DataFrame, splits: dict):
    """results/analysis/: quality vs training time (lab4 + boost, like lab4's f1_vs_time.png) and how the boost models
    do on lab4's hardest images (results/analysis/hardest_images.json)."""
    import matplotlib.pyplot as plt

    out = ctx.results / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    lab4 = pd.read_csv(C.RESULTS_DIR / "experiments.csv")
    fig, ax = plt.subplots(figsize=(11, 5.8))
    groups = [("lab4 grid + stage I (64 / 128 px)", "#b9c6d6", lab4[lab4.stage != "BONUS"]),
              ("lab4 bonus (ConvNeXt-Tiny)", "#7fb8a8", lab4[lab4.stage == "BONUS"]),
              ("boost, scratch", "#ee7733", df[df.track == "scratch"]),
              ("boost, pretrained", "#11b090", df[df.track == "pretrained"])]
    for label, colour, d in groups:
        ax.scatter(d.train_time_total_s, d.cv_f1_mean, s=46 if label.startswith("boost") else 30, color=colour,
                   edgecolor="white", linewidth=0.8, label=label, zorder=3)
    names = {"S_flowernet_recipe_128": "lab4 architecture, new recipe", "S_resflownet_160": "ResFlowerNet 160 px",
             "S_resflownet_large_192": "ResFlowerNet-L 192 px", "P_convnext_small_224": "ConvNeXt-Small",
             "P_effnetv2_s_224": "EfficientNetV2-S", "P_convnext_base_224": "ConvNeXt-Base"}
    offsets = {"S_resflownet_160": (-20, -14), "S_resflownet_large_192": (-60, 8), "P_convnext_small_224": (-70, 7),
               "P_convnext_base_224": (6, -10), "P_effnetv2_s_224": (4, -13)}
    for _, r in df.iterrows():
        ax.annotate(names.get(r.exp_id, r.exp_id), (r.train_time_total_s, r.cv_f1_mean),
                    xytext=offsets.get(r.exp_id, (6, -3)), textcoords="offset points", fontsize=8.5, color="#333333")
    for exp_id, text, off in (("I_combined_128_long", "lab4 best own model", (6, -10)),
                              ("X_convnext_tiny_224", "ConvNeXt-Tiny (lab4)", (-118, -3))):
        r = lab4[lab4.exp_id == exp_id].iloc[0]
        ax.annotate(text, (r.train_time_total_s, r.cv_f1_mean), xytext=off, textcoords="offset points",
                    fontsize=8.5, color="#555555")
    ax.set_xscale("log")
    ax.set_xlabel("Total training time for 5 folds (s, log scale, RTX 4060 Laptop GPU)")
    ax.set_ylabel("CV macro-F1 (mean of the 5 folds)")
    ax.set_title("Quality vs training time: lab4 grid and bonus boost", loc="left")
    ax.grid(color="#e5e5e5", zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "f1_vs_time.png", dpi=100)
    plt.close(fig)

    # lab4's hardest CV images: how many of them does each boost model / submission get right (out-of-fold)?
    hard_path = C.RESULTS_DIR / "analysis" / "hardest_images.json"
    if not hard_path.exists():
        return
    labels = np.array(splits["labels"])
    hard70 = np.array([h["i"] for h in json.loads(hard_path.read_text())])
    own = pd.read_csv(C.RESULTS_DIR / "experiments.csv")
    own = [e for e in own.exp_id if e != REFERENCES["pretrained"]]
    preds = np.stack([np.load(C.RESULTS_DIR / "runs" / e / "oof_pred.npy") for e in own])
    cv = preds[0] >= 0
    wrong = np.zeros(len(labels))
    wrong[cv] = (preds[:, cv] != labels[cv]).mean(0)
    hard75 = np.where(cv & (wrong >= 0.75))[0]
    items = [(e, C.RESULTS_DIR / "runs" / e / "oof_pred.npy") for e in REFERENCES.values()]
    items += [(e, ctx.results / "runs" / e / "oof_pred.npy") for e in df.exp_id]
    res = []
    for name, path in items:
        pred = np.load(path)
        res.append({"model": name, "right_of_70_missed_by_all_lab4_models": int((pred[hard70] == labels[hard70]).sum()),
                    "right_of_434_missed_by_75pct": int((pred[hard75] == labels[hard75]).sum())})
    sub = json.loads((ctx.results / "submission.json").read_text()) if (ctx.results / "submission.json").exists() else {}
    for track, s in sub.items():
        members = s["members"].split(" + ")
        probs = [np.load((C.RESULTS_DIR if m in REFERENCES.values() else ctx.results) / "runs" / m / "oof_prob.npy")
                 .astype(np.float32) for m in members]
        pred = np.mean(probs, 0).argmax(1)
        res.append({"model": f"submission ({track}): {s['members']}",
                    "right_of_70_missed_by_all_lab4_models": int((pred[hard70] == labels[hard70]).sum()),
                    "right_of_434_missed_by_75pct": int((pred[hard75] == labels[hard75]).sum())})
    pd.DataFrame(res).to_csv(out / "hardest_images_check.csv", index=False)
    C.log.info("  analysis: f1_vs_time.png, hardest_images_check.csv")


# ----------------------------------------------------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--steps", nargs="+", choices=STEPS + ["all"], default=["all"])
    p.add_argument("--smoke", action="store_true", help="quick check: 2 folds, 2 epochs, max 64 px, separate folders")
    p.add_argument("--device", help="force a device (cuda / mps / cpu)")
    p.add_argument("--only", nargs="+", help="run only these experiment ids")
    args = p.parse_args()
    steps = STEPS if "all" in args.steps else [s for s in STEPS if s in args.steps]
    ctx = Ctx(args)
    log_path = C.setup_logging(ctx.results / "logs", "boost")
    hw = C.hardware_info()
    C.log.info("Lab 4 boost | steps %s | device %s | smoke %s | log %s", steps, ctx.device, ctx.smoke, log_path.name)
    C.log.info("Hardware: %s", json.dumps(hw))
    if ctx.device.type != "cuda" and not args.smoke:
        C.log.error("No CUDA GPU found by PyTorch (use --smoke to test on CPU).")
        sys.exit(1)
    (ctx.results / "hardware.json").write_text(json.dumps(hw, indent=1))
    (ctx.results / "configs.json").write_text(json.dumps([c.to_dict() for c in SCRATCH + PRETRAINED], indent=1))
    t0 = time.time()
    for step in steps:
        ts = time.time()
        globals()[f"step_{step}"](ctx)
        C.log.info("== step %s finished in %.1f min ==", step, (time.time() - ts) / 60)
    C.log.info("ALL DONE in %.1f min.", (time.time() - t0) / 60)


if __name__ == "__main__":
    main()
