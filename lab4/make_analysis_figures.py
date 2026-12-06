"""Recreates the extra analysis outputs used in ANALYSIS.md (§5 and §9) from committed results only.

    python lab4/make_analysis_figures.py

Reads:
    results/experiments.csv            one row per experiment (CV F1, training time, ...)
    results/runs/<exp_id>/oof_pred.npy out-of-fold prediction of every image (-1 for the test images)
    processed_data/splits.json         image list, labels, CV / test split
    data/flower_photos/                the photos, only for the image grid (git-ignored: `python lab4/run_all.py
                                       --steps prep` downloads them)
Writes:
    results/analysis/f1_vs_time.png         CV macro-F1 vs total training time, all experiments (ANALYSIS.md §5)
    results/analysis/hardest_images.json    the CV images misclassified by every one of our own models (§9)
    results/analysis/hardest_images.png     the first 24 of them, with our models' and ConvNeXt's predictions (§9)

Needs only numpy, pandas, matplotlib and pillow (no PyTorch, no GPU).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

LAB_DIR = Path(__file__).resolve().parent
RESULTS = LAB_DIR / "results"
RUNS = RESULTS / "runs"
OUT = RESULTS / "analysis"
PHOTOS = LAB_DIR / "data" / "flower_photos"

BONUS_ID = "X_convnext_tiny_224"
N_GRID = 24          # images shown in hardest_images.png (4 rows x 6)
GRID_COLS = 6

# Points labelled in f1_vs_time.png: exp_id -> (label, text offset in points)
CHART_LABELS = {
    "A_conv0": ("MLP on pixels", (6, 4)),
    "G_aug-none": ("no augmentation", (6, 4)),
    "H_pixel_gru": ("GRU on pixel rows", (-130, 0)),
    "C_sigmoid": ("sigmoid", (6, -12)),
    "BASE": ("baseline", (6, -10)),
    "A_conv5_pool": ("5 conv + pool", (-88, 6)),
    "I_combined_64": ("combined, 64 px", (6, 4)),
    "I_combined_128": ("combined, 128 px", (6, 4)),
    "I_combined_128_long": ("best own model (128 px, patience 15)", (-215, 8)),
    "A_conv1_nopool": ("1 conv, no pooling", (6, 4)),
    "A_conv2_nopool": ("2 conv, no pooling", (6, 4)),
    "A_conv3_nopool": ("3 conv, no pooling (134 M params)", (-195, 8)),
    BONUS_ID: ("ConvNeXt-Tiny (bonus)", (-135, 6)),
}
GROUPS = [  # (legend label, colour, row filter)
    ("Grid (stages A–H, 64 px)", "#2a78d6", lambda d: ~d.stage.isin(["I", "BONUS"])),
    ("Stage I (combined)", "#ee7733", lambda d: d.stage == "I"),
    ("Bonus (pretrained ConvNeXt)", "#11b090", lambda d: d.stage == "BONUS"),
]


def f1_vs_time(exp: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.6))
    for label, colour, sel in GROUPS:
        d = exp[sel(exp)]
        ax.scatter(d.train_time_total_s, d.cv_f1_mean, s=36, color=colour, edgecolor="white", linewidth=0.8,
                   label=label, zorder=3)
    for _, r in exp[exp.exp_id.isin(CHART_LABELS)].iterrows():
        text, offset = CHART_LABELS[r.exp_id]
        ax.annotate(text, (r.train_time_total_s, r.cv_f1_mean), xytext=offset, textcoords="offset points",
                    fontsize=9, color="#333333")
    ax.set_xscale("log")
    ticks = [15, 20, 30, 50, 100, 200, 300, 500]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Total training time for 5 folds (s, log scale, RTX 4060 Laptop GPU)")
    ax.set_ylabel("CV macro-F1")
    ax.set_title(f"Quality vs training time, all {len(exp)} experiments", loc="left")
    ax.grid(color="#e5e5e5", zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower right", frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "f1_vs_time.png", dpi=100)
    plt.close(fig)


def hardest_images(exp: pd.DataFrame, splits: dict) -> list[dict]:
    """CV images that every own model (all experiments except the bonus) misclassified out-of-fold."""
    y = np.array(splits["labels"])
    classes, paths = splits["classes"], splits["paths"]
    own = [e for e in exp.exp_id if e != BONUS_ID]
    preds = np.stack([np.load(RUNS / e / "oof_pred.npy") for e in own])      # (models, images); -1 = test image
    cv_mask = preds[0] >= 0
    assert (preds[:, cv_mask] >= 0).all() and cv_mask.sum() == len(splits["cv"])
    idx = np.where(cv_mask)[0]
    wrong = (preds[:, cv_mask] != y[cv_mask]).mean(axis=0)                    # share of models that got it wrong
    bonus = np.load(RUNS / BONUS_ID / "oof_pred.npy")

    print(f"{len(own)} own models, {cv_mask.sum()} CV images")
    for t in (1.0, 0.9, 0.75, 0.5):
        print(f"  misclassified by >= {t:4.0%} of the models: {(wrong >= t).sum()}")
    hard = idx[wrong >= 0.75]
    print("  per true class (>= 75 %):", pd.Series([classes[y[i]] for i in hard]).value_counts().to_dict())
    bonus_err = np.where(cv_mask & (bonus != y))[0]
    print(f"  ConvNeXt OOF errors: {len(bonus_err)}, of which also missed by >= 75 % of our models: "
          f"{np.isin(bonus_err, hard).sum()}")

    out = []
    for j in np.where(wrong == 1.0)[0]:
        i = idx[j]
        vals, counts = np.unique(preds[:, i], return_counts=True)
        out.append({"i": int(i), "path": paths[i], "true": classes[y[i]], "wrong_frac": float(wrong[j]),
                    "most_pred": classes[vals[np.argmax(counts)]], "bonus": classes[bonus[i]]})
    print(f"Misclassified by all {len(own)} models: {len(out)}, "
          f"ConvNeXt right on {sum(o['bonus'] == o['true'] for o in out)}")
    with open(OUT / "hardest_images.json", "w") as f:
        json.dump(out, f, indent=1)
    return out


def hardest_grid(items: list[dict], n_models: int) -> None:
    if not PHOTOS.is_dir():
        print(f"Photos not found in {PHOTOS}: run `python lab4/run_all.py --steps prep` first. "
              "hardest_images.png was not written.")
        return
    items = items[:N_GRID]
    rows = -(-len(items) // GRID_COLS)
    fig, axes = plt.subplots(rows, GRID_COLS, figsize=(14.4, 2.6 * rows))
    for ax in axes.flat:
        ax.axis("off")
    for ax, it in zip(axes.flat, items):
        with Image.open(PHOTOS / it["path"]) as im:
            ax.imshow(im.convert("RGB"))
        colour = "black" if it["bonus"] == it["true"] else "darkred"
        ax.set_title(f"#{it['i']}  true: {it['true']}\nour models: {it['most_pred']} | ConvNeXt: {it['bonus']}",
                     fontsize=8, color=colour)
    fig.suptitle(f"Images misclassified by all {n_models} own models (OOF predictions). "
                 "Red title = the pretrained ConvNeXt also gets it wrong", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "hardest_images.png", dpi=100)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    exp = pd.read_csv(RESULTS / "experiments.csv")
    with open(LAB_DIR / "processed_data" / "splits.json") as f:
        splits = json.load(f)
    f1_vs_time(exp)
    items = hardest_images(exp, splits)
    hardest_grid(items, n_models=int((exp.exp_id != BONUS_ID).sum()))
    print(f"Written to {OUT}")


if __name__ == "__main__":
    main()
