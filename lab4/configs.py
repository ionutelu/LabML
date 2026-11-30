"""The experiment grid.

A full Cartesian grid over all factors of the assignment would be > 100 000 configurations x 5 folds - impossible. We
run a STAGED grid search instead ("one factor group at a time"):

    BASE        baseline (Config defaults in common.py)
    A .. H      vary ONE group of hyperparameters around the baseline (small full grid inside the group)
    I           combine the winners of A .. H (chosen automatically by mean CV macro-F1), at 64 and 128 px

Because only one group changes per comparison, every stage directly answers "how does this hyperparameter affect the
prediction quality and the training time?".
"""

from __future__ import annotations

from dataclasses import replace

from common import Config

BASE = Config()

# Which Config fields each stage is about - used to combine the stage winners in stage I
STAGE_KEYS = {
    "A": ("n_conv", "pool"),
    "B": ("hidden",),
    "C": ("activation",),
    "D": ("lr",),
    "E": ("l1", "l2"),
    "F": ("dropout", "batchnorm"),
    "G": ("aug",),
    "H": ("rnn", "n_conv"),
}
STAGE_TITLES = {
    "BASE": "Baseline",
    "A": "Convolution layers and pooling",
    "B": "Hidden dense layers and neurons",
    "C": "Activation function",
    "D": "Learning rate",
    "E": "L1 / L2 regularisation",
    "F": "Dropout and batch normalisation",
    "G": "Data augmentation",
    "H": "Recurrence (GRU / LSTM)",
    "I": "Combination of the stage winners",
}


def _fmt(v: float) -> str:
    return f"{v:g}"


def _make(stage: str, exp_id: str, description: str, **changes) -> Config:
    return replace(BASE, stage=stage, exp_id=exp_id, description=description, **changes)


def stage_configs() -> dict[str, list[Config]]:
    """Stages BASE and A..H. Configs identical to the baseline are left out (the baseline is the reference of every
    stage)."""
    s: dict[str, list[Config]] = {"BASE": [replace(BASE, save_all_folds=True)]}

    # A - 0..6 conv blocks with pooling; without pooling only 1..3 blocks (the flattened vector, and so the first dense
    #     layer, grows 4x per missing pooling layer: 3 blocks without pooling at 64 px -> 128*64*64 = 524k inputs ->
    #     134 M weights in the first dense layer alone)
    a = [_make("A", "A_conv0", "0 conv layers = MLP on raw pixels", n_conv=0)]
    a += [_make("A", f"A_conv{n}_pool", f"{n} conv layers + max pooling", n_conv=n) for n in (1, 2, 4, 5, 6)]
    a += [_make("A", f"A_conv{n}_nopool", f"{n} conv layers, no pooling", n_conv=n, pool=False) for n in (1, 2, 3)]
    s["A"] = a

    # B - 1..3 hidden layers, first layer 64..512 neurons, every next layer half as wide
    b = []
    for n_hidden in (1, 2, 3):
        for width in (64, 128, 256, 512):
            hidden = tuple(width // 2**i for i in range(n_hidden))
            if hidden != BASE.hidden:
                b.append(_make("B", f"B_h{n_hidden}_{width}", f"hidden layers {'-'.join(map(str, hidden))}",
                               hidden=hidden))
    s["B"] = b

    # C - activation functions
    s["C"] = [_make("C", f"C_{a}", f"activation {a}", activation=a)
              for a in ("leaky_relu", "elu", "gelu", "tanh", "sigmoid")]

    # D - learning rate (Adam)
    s["D"] = [_make("D", f"D_lr{_fmt(lr)}", f"learning rate {_fmt(lr)}", lr=lr) for lr in (1e-2, 3e-3, 3e-4, 1e-4)]

    # E - L1 x L2 grid (+ one strong L1)
    e = []
    for l1 in (0.0, 1e-6, 1e-5):
        for l2 in (0.0, 1e-4, 1e-3):
            if (l1, l2) != (0.0, 0.0):
                e.append(_make("E", f"E_l1-{_fmt(l1)}_l2-{_fmt(l2)}", f"L1 {_fmt(l1)}, L2 {_fmt(l2)}", l1=l1, l2=l2))
    e.append(_make("E", "E_l1-0.0001_l2-0", "L1 0.0001, L2 0", l1=1e-4))
    s["E"] = e

    # F - dropout 0..0.5 x with / without batch normalisation
    s["F"] = [
        _make("F", f"F_do{_fmt(d)}_{'bn' if bn else 'nobn'}", f"dropout {_fmt(d)}, {'with' if bn else 'without'} BN",
              dropout=d, batchnorm=bn)
        for bn in (True, False) for d in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
        if (d, bn) != (BASE.dropout, BASE.batchnorm)
    ]

    # G - augmentation
    s["G"] = [_make("G", f"G_aug-{a}", f"augmentation: {a}", aug=a) for a in ("none", "flip")]

    # H - recurrence: CNN feature-map rows -> GRU / LSTM, and a pure RNN on the pixel rows
    s["H"] = [
        _make("H", "H_cnn_gru", "3 conv + GRU over feature-map rows", rnn="gru"),
        _make("H", "H_cnn_lstm", "3 conv + LSTM over feature-map rows", rnn="lstm"),
        _make("H", "H_pixel_gru", "GRU over the pixel rows (no conv)", rnn="gru", n_conv=0),
    ]
    return s


def stage_winner(df, stage: str):
    """Best row (mean CV macro-F1) among the stage's experiments and the baseline. Ties -> fewer parameters."""
    cand = df[df["stage"].isin([stage, "BASE"])]
    cand = cand.sort_values(["cv_f1_mean", "n_params"], ascending=[False, True])
    return cand.iloc[0]


def combined_configs(df) -> list[Config]:
    """Stage I: baseline + the winning values of every stage A..H.

    I_combined_64        winners combined, 64 px
    I_combined_128       same at 128 px (more detail; pooling keeps the dense layer size in check)
    I_combined_128_long  same, max 100 epochs and patience 15 (in case early stopping cut the strong augmentation short)
    """
    changes, notes = {}, []
    for stage in "ABCDEFG":
        w = stage_winner(df, stage)
        for key in STAGE_KEYS[stage]:
            val = w[key]
            if key == "hidden":
                val = tuple(int(v) for v in str(val).split("-"))
            elif key in ("n_conv",):
                val = int(val)
            elif key in ("pool", "batchnorm"):
                val = bool(val)
            elif key in ("lr", "l1", "l2", "dropout"):
                val = float(val)
            changes[key] = val
        notes.append(f"{stage}:{w['exp_id']}")
    # H: only take the recurrent part if it beat the (non-recurrent) baseline; it brings its own n_conv
    wh = stage_winner(df, "H")
    if wh["rnn"] != "none":
        changes["rnn"] = wh["rnn"]
        if int(wh["n_conv"]) == 0:
            changes["n_conv"] = 0
    notes.append(f"H:{wh['exp_id']}")

    desc = "winners " + ", ".join(notes)
    base = replace(BASE, stage="I", save_all_folds=True, **changes)
    return [
        replace(base, exp_id="I_combined_64", description=desc + " | 64 px"),
        replace(base, exp_id="I_combined_128", description=desc + " | 128 px", img_size=128),
        replace(base, exp_id="I_combined_128_long", description=desc + " | 128 px, 100 ep, patience 15",
                img_size=128, max_epochs=100, patience=15),
    ]


# CPU vs GPU benchmark: 4 different architectures, fold 0, exactly 10 epochs (equal work on both devices)
BENCHMARK = [
    _make("BENCH", "bench_mlp", "MLP on pixels (0 conv)", n_conv=0),
    _make("BENCH", "bench_cnn3", "baseline CNN (3 conv)"),
    _make("BENCH", "bench_cnn6", "deep CNN (6 conv)", n_conv=6),
    _make("BENCH", "bench_cnn3_gru", "3 conv + GRU", rnn="gru"),
]
BENCHMARK_EPOCHS = 10

# Bonus: ImageNet-pretrained ConvNeXt-Tiny fine-tuned at 224 px (transfer learning) - same folds, same test set
BONUS = [
    replace(BASE, stage="BONUS", exp_id="X_convnext_tiny_224", arch="convnext_tiny",
            description="ImageNet-pretrained ConvNeXt-Tiny, fine-tuned, 224 px",
            img_size=224, batch_size=32, lr=1e-4, optimizer="adamw", l2=0.05, max_epochs=15, patience=4,
            amp=True, save_all_folds=True),
]
