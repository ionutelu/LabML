"""Runs the whole Lab 4 pipeline unattended. Resumable: finished parts are skipped when started again.

    python lab4/run_all.py                         # everything (what the GPU machine runs)
    python lab4/run_all.py --steps grid combined   # only some steps
    python lab4/run_all.py --smoke                 # 2-minute check on any machine (separate output folders)

Steps (in this order):
    prep       download tf_flowers, cache resized tensors (64 / 128 / 224 px), check the fixed splits
    grid       BASE + stages A..H, 5-fold CV each                                 -> results/runs/<exp_id>/
    combined   stage I: winners of A..H combined (64 / 128 px)                     -> results/runs/I_*/
    final      best own model: retrain on all CV images, evaluate once on the test set -> results/final/own_model/
    benchmark  CPU vs GPU time for 4 architectures (10 epochs each)               -> results/benchmark.csv
    bonus      pretrained ConvNeXt-Tiny (transfer learning), 5-fold CV + test     -> results/runs/X_*/, results/final/bonus/
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no windows pop up, plots go straight to PNG files

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

import common as C
import configs as G

STEPS = ["prep", "grid", "combined", "final", "benchmark", "bonus"]


class Ctx:
    """What every step needs: device, output folders, smoke settings, data cache."""

    def __init__(self, args):
        self.smoke = args.smoke
        self.device = C.get_device(args.device)
        self.results = C.LAB_DIR / ("results_smoke" if args.smoke else "results")
        self.models = C.LAB_DIR / ("models_smoke" if args.smoke else "models")
        self.folds = [0, 1] if args.smoke else list(range(C.N_FOLDS))
        self.only = set(args.only or [])
        self._data: dict = {}

    def data(self, size: int, device=None):
        device = device or self.device
        key = (size, str(device))
        if key not in self._data:
            self._data.clear()                 # keep only one image size in GPU memory
            if device.type == "cuda":
                torch.cuda.empty_cache()
            self._data[key] = C.load_dataset(size, device)
        return self._data[key]

    def adapt(self, cfg: C.Config) -> C.Config:
        """Smoke test: 2 epochs, max 64 px."""
        if not self.smoke:
            return cfg
        return replace(cfg, max_epochs=2, patience=2, img_size=min(cfg.img_size, 64))


# ----------------------------------------------------------------------------------------------------------------------

def step_prep(ctx: Ctx):
    splits = C.make_splits()
    for size in (64, 128) if not ctx.smoke else (64,):
        C.build_cache(size)
    C.log.info("Data ready: %d images, %d CV / %d test", len(splits["paths"]), len(splits["cv"]), len(splits["test"]))


def run_configs(ctx: Ctx, cfgs: list[C.Config], title: str):
    splits = C.load_splits()
    cfgs = [c for c in cfgs if not ctx.only or c.exp_id in ctx.only]
    todo = [c for c in cfgs if not (ctx.results / "runs" / c.exp_id / "summary.json").exists()]
    C.log.info("== %s: %d experiments, %d already done, %d to run ==", title, len(cfgs), len(cfgs) - len(todo), len(todo))
    t_start, failed = time.time(), []
    for i, cfg in enumerate(todo, 1):
        cfg = ctx.adapt(cfg)
        C.log.info("[%d/%d] %s  (%s)", i, len(todo), cfg.exp_id, cfg.description)
        try:
            x, y, _ = ctx.data(cfg.img_size)
            s = C.run_experiment(cfg, x, y, splits, ctx.device, ctx.results, ctx.models, folds=ctx.folds)
            C.log.info("  -> CV macro-F1 %.4f +- %.4f | %s params | %.1f MB | %.0fs", s["cv_f1_mean"], s["cv_f1_std"],
                       f"{s['n_params']:,}", s["size_mb"], s["time_total_s"])
        except Exception:  # noqa: BLE001 - one broken experiment (e.g. out of memory) must not stop the night run
            failed.append(cfg.exp_id)
            C.log.error("  !! %s failed:\n%s", cfg.exp_id, traceback.format_exc())
            (ctx.results / "runs" / cfg.exp_id).mkdir(parents=True, exist_ok=True)
            (ctx.results / "runs" / cfg.exp_id / "error.txt").write_text(traceback.format_exc())
            if ctx.device.type == "cuda":
                torch.cuda.empty_cache()
        C.experiments_table(ctx.results)
        elapsed = time.time() - t_start
        C.log.info("  elapsed %.1f min, estimated remaining for this step %.1f min",
                   elapsed / 60, elapsed / i * (len(todo) - i) / 60)
    if failed:
        C.log.warning("Failed experiments in %s: %s (start the script again to retry them)", title, failed)


def step_grid(ctx: Ctx):
    stages = G.stage_configs()
    if ctx.smoke:
        stages = {k: v[:1] for k, v in stages.items()}
    for stage, cfgs in stages.items():
        run_configs(ctx, cfgs, f"Stage {stage} - {G.STAGE_TITLES[stage]}")


def step_combined(ctx: Ctx):
    df = C.experiments_table(ctx.results)
    df = df[df["stage"].isin(["BASE", *"ABCDEFGH"])]
    missing = {"BASE", *"ABCDEFGH"} - set(df["stage"])
    if missing:
        C.log.warning("Stage I uses the winners of A..H, but these stages have no results yet: %s", sorted(missing))
        if "BASE" in missing:
            return
    cfgs = G.combined_configs(df)
    (ctx.results / "stage_I_choice.json").write_text(json.dumps([c.to_dict() for c in cfgs], indent=1))
    for c in cfgs:
        C.log.info("Stage I config %s: %s", c.exp_id, c.description)
    run_configs(ctx, cfgs, "Stage I - " + G.STAGE_TITLES["I"])


def evaluate_test(ctx: Ctx, cfg: C.Config, models: list, out_dir: Path, label: str) -> dict:
    """Evaluate one model or the softmax average of several models on the hold-out test set."""
    splits = C.load_splits()
    x, y, _ = ctx.data(cfg.img_size)
    test_idx = torch.as_tensor(splits["test"], device=ctx.device)
    prob = 0
    for m in models:
        prob = prob + torch.softmax(C.predict_logits(m.to(ctx.device), x, test_idx, ctx.device, cfg), 1).cpu().numpy()
    prob = prob / len(models)
    pred, true = prob.argmax(1), np.array(splits["labels"])[splits["test"]]
    cm = confusion_matrix(true, pred, labels=range(C.N_CLASSES))
    res = {
        "label": label, "exp_id": cfg.exp_id, "n_models": len(models),
        "test_f1": float(f1_score(true, pred, average="macro")), "test_acc": float(accuracy_score(true, pred)),
        "report": classification_report(true, pred, target_names=C.CLASSES, output_dict=True),
        "confusion_matrix": cm.tolist(),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = label.replace(" ", "_")
    np.save(out_dir / f"test_prob_{tag}.npy", prob.astype(np.float32))
    C.plot_confusion(cm, f"{cfg.exp_id} - {label}: test macro-F1 {res['test_f1']:.3f}", out_dir / f"test_cm_{tag}.png")
    C.log.info("  TEST %-28s macro-F1 %.4f  acc %.4f", label, res["test_f1"], res["test_acc"])
    return res


def load_fold_models(ctx: Ctx, cfg: C.Config) -> list:
    paths = [ctx.models / cfg.exp_id / f"fold{k}.pt" for k in ctx.folds]
    if not all(p.exists() for p in paths):
        return []
    models = []
    for p in paths:
        m = C.build_model(cfg)
        m.load_state_dict(torch.load(p, map_location="cpu"))
        models.append(m)
    return models


def step_final(ctx: Ctx):
    """Best own model (highest mean CV macro-F1, stages BASE / A..I): retrain on ALL CV images for the mean early-stop
    epoch count, then evaluate ONCE on the hold-out test set. Also the 5 fold models as an ensemble."""
    df = C.experiments_table(ctx.results)
    df = df[~df["stage"].isin(["BONUS"])]
    if df.empty:
        C.log.warning("final: no experiments yet")
        return
    best = df.iloc[0]
    cfg = ctx.adapt(C.Config.from_dict(json.loads((ctx.results / "runs" / best["exp_id"] / "summary.json").read_text())["config"]))
    out = ctx.results / "final" / "own_model"
    if (out / "summary.json").exists():
        C.log.info("final: already done (%s)", out)
        return
    epochs = max(1, int(round(best["best_epoch_mean"])))
    C.log.info("== Final model: %s (CV macro-F1 %.4f), retrain on all %d CV images for %d epochs ==",
               cfg.exp_id, best["cv_f1_mean"], len(C.load_splits()["cv"]), epochs)
    splits = C.load_splits()
    x, y, _ = ctx.data(cfg.img_size)
    res = C.train_model(cfg, x, y, splits["cv"], None, ctx.device, seed=C.SEED, fixed_epochs=epochs, log_every=5)
    model = res.pop("model")

    out.mkdir(parents=True, exist_ok=True)
    size_mb = C.model_size_mb(model, ctx.models / "final_model.pt")
    if size_mb <= C.MAX_COMMIT_MB:
        C.model_size_mb(model, out / "final_model.pt")      # small enough to commit -> analysis notebooks can load it
    results = [evaluate_test(ctx, cfg, [model], out, "retrained on all CV data")]
    fold_models = load_fold_models(ctx, cfg)
    if fold_models:
        results.append(evaluate_test(ctx, cfg, fold_models, out, f"ensemble of {len(fold_models)} fold models"))

    (out / "history.json").write_text(json.dumps(res["history"]))
    (out / "model_summary.txt").write_text(describe_model(cfg), encoding="utf-8")
    summary = {"config": cfg.to_dict(), "cv_f1_mean": float(best["cv_f1_mean"]), "epochs": epochs,
               "n_params": C.count_params(model), "size_mb": size_mb, "train_time_s": res["train_time_s"],
               "device": str(ctx.device), "test": results}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


def describe_model(cfg: C.Config) -> str:
    """torchinfo table + forward-hook shape trace (the 'sizes of the vectors / matrices' of the assignment)."""
    lines = [f"Config: {json.dumps(cfg.to_dict())}", ""]
    model = C.build_model(cfg)
    try:
        from torchinfo import summary

        lines.append(str(summary(model, input_size=(1, 3, cfg.img_size, cfg.img_size), device="cpu", verbose=0,
                                 col_names=("input_size", "output_size", "num_params"))))
    except Exception as e:  # noqa: BLE001
        lines.append(f"(torchinfo not available: {e})")
    lines += ["", "Forward-hook trace (layer, type, output shape, parameters):"]
    for name, kind, shape, n in C.shape_trace(model, cfg.img_size):
        lines.append(f"  {name:<28} {kind:<14} {str(shape):<22} {n:>12,}")
    lines.append(f"\nTotal parameters: {C.count_params(model):,}")
    return "\n".join(lines)


def step_benchmark(ctx: Ctx):
    path = ctx.results / "benchmark.csv"
    df = pd.read_csv(path) if path.exists() else pd.DataFrame()
    devices = [torch.device("cuda")] if torch.cuda.is_available() else []
    devices += [torch.device("mps")] if torch.backends.mps.is_available() else []
    devices += [torch.device("cpu")]
    (ctx.results / "benchmark_hardware.json").write_text(json.dumps(C.hardware_info(), indent=1))
    epochs = 1 if ctx.smoke else G.BENCHMARK_EPOCHS
    cfgs = G.BENCHMARK[:2] if ctx.smoke else G.BENCHMARK
    splits = C.load_splits()
    fold = splits["folds"][0]
    C.log.info("== CPU vs GPU benchmark: %d configs x %s, %d epochs ==", len(cfgs), [d.type for d in devices], epochs)
    for cfg in cfgs:
        for dev in devices:
            if len(df) and ((df["exp_id"] == cfg.exp_id) & (df["device"] == dev.type)).any():
                continue
            x, y, _ = ctx.data(cfg.img_size, dev)
            res = C.train_model(cfg, x, y, fold["train"], fold["val"], dev, seed=C.SEED, fixed_epochs=epochs,
                                eval_train=False)
            tt = res["history"]["train_time"]
            row = {"exp_id": cfg.exp_id, "description": cfg.description, "device": dev.type,
                   "hardware": C.hardware_info().get("gpu") if dev.type != "cpu" else C.cpu_name(),
                   "epochs": epochs, "n_params": C.count_params(res["model"]),
                   "train_time_s": res["train_time_s"], "total_time_s": res["total_time_s"],
                   "first_epoch_s": tt[0], "epoch_s_after_first": float(np.mean(tt[1:])) if len(tt) > 1 else tt[0],
                   "val_f1": res["val_f1"]}
            C.log.info("  %-16s %-5s %.2f s/epoch (train)  total %.0fs  val F1 %.3f", cfg.exp_id, dev.type,
                       row["epoch_s_after_first"], row["total_time_s"], row["val_f1"])
            df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
            df.to_csv(path, index=False)
            del res
            ctx._data.clear()


def step_bonus(ctx: Ctx):
    cfgs = [replace(c, max_epochs=1) if ctx.smoke else c for c in G.BONUS]
    for cfg in cfgs:
        C.build_cache(ctx.adapt(cfg).img_size)
    run_configs(ctx, cfgs, "Bonus - transfer learning")
    for cfg in cfgs:
        cfg = ctx.adapt(cfg)
        out = ctx.results / "final" / "bonus" / cfg.exp_id
        if (out / "summary.json").exists() or not (ctx.results / "runs" / cfg.exp_id / "summary.json").exists():
            continue
        models = load_fold_models(ctx, cfg)
        if models:
            res = evaluate_test(ctx, cfg, models, out, f"ensemble of {len(models)} fold models")
            (out / "summary.json").write_text(json.dumps({"config": cfg.to_dict(), "test": [res]}, indent=1))


# ----------------------------------------------------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--steps", nargs="+", choices=STEPS + ["all"], default=["all"])
    p.add_argument("--smoke", action="store_true", help="tiny run (1 config per stage, 2 folds, 2 epochs) to test the code")
    p.add_argument("--device", help="force a device (cuda / mps / cpu)")
    p.add_argument("--allow-cpu", action="store_true", help="allow the full run without a GPU (very slow)")
    p.add_argument("--only", nargs="+", help="run only these experiment ids")
    args = p.parse_args()
    steps = STEPS if "all" in args.steps else [s for s in STEPS if s in args.steps]

    ctx = Ctx(args)
    log_path = C.setup_logging(ctx.results / "logs")
    hw = C.hardware_info()
    C.log.info("Lab 4 run | steps %s | device %s | smoke %s | log %s", steps, ctx.device, ctx.smoke, log_path.name)
    C.log.info("Hardware: %s", json.dumps(hw))
    if ctx.device.type != "cuda" and not (args.smoke or args.allow_cpu):
        C.log.error("No CUDA GPU found by PyTorch. Most likely the CPU-only torch wheel is installed - see README.md, "
                    "'Install PyTorch with CUDA'. (Use --allow-cpu to run anyway.)")
        sys.exit(1)
    ctx.results.mkdir(parents=True, exist_ok=True)
    (ctx.results / "hardware.json").write_text(json.dumps(hw, indent=1))

    t0 = time.time()
    for step in steps:
        ts = time.time()
        globals()[f"step_{step}"](ctx)
        C.log.info("== step %s finished in %.1f min ==", step, (time.time() - ts) / 60)
    C.log.info("ALL DONE in %.1f min. Now commit and push lab4/results (see README.md).", (time.time() - t0) / 60)


if __name__ == "__main__":
    main()
