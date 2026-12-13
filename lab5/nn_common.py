"""Shared PyTorch helpers for the CNN and LSTM/GRU notebooks: windows, scaling, training loop, forecasts.

Residual design (lesson from XGBoost): the network predicts the deviation from the weekly profile for the next
24 hours; forecast = profile + deviation. Training uses `traffic_clean`, validation and test inputs/scores use the
observed `traffic_volume`.
"""

import copy
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

import common as C

N_OUT = 24                     # one network predicts t+1 … t+24; we read h = 1, 6, 24
PAST_CHANNELS = ["dev", "profile", "hour_sin", "hour_cos", "non_workday"]
FUTURE_CHANNELS = ["profile", "is_holiday", "near_holiday"]
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")   # Apple GPU: ~4.5x faster than CPU here
N_SHORTCUT = 3                 # the last 3 deviations are also passed straight to the dense head (see the notebooks)
N_FUTURE_INPUTS = N_OUT * len(FUTURE_CHANNELS) + N_SHORTCUT


def near_holiday(df: pd.DataFrame) -> pd.Series:
    """Day before or after a holiday (and not a holiday itself)."""
    hol = pd.DatetimeIndex(df.index[df["is_holiday"]].normalize().unique())
    day = df.index.normalize()
    return pd.Series((day.isin(hol + pd.Timedelta("1D")) | day.isin(hol - pd.Timedelta("1D"))) & ~df["is_holiday"],
                     index=df.index)


class WindowData:
    """All hourly inputs as arrays, scaled with statistics from the fitting period (up to `fit_end`)."""

    def __init__(self, d: pd.DataFrame, fit_end: str):
        self.d, self.fit_end = d, pd.Timestamp(fit_end)
        self.profile = C.weekly_profile(d, fit_end)
        dev_clean = d["traffic_clean"] - self.profile
        self.dev_scale = float(dev_clean.loc[:fit_end].std())
        self.prof_mean = float(self.profile.loc[:fit_end].mean())
        self.prof_std = float(self.profile.loc[:fit_end].std())
        prof_z = (self.profile - self.prof_mean) / self.prof_std
        calendar = np.column_stack([prof_z,
                                    np.sin(2 * np.pi * d["hour"] / 24), np.cos(2 * np.pi * d["hour"] / 24),
                                    (~d["is_workday"]).astype(float)])
        # past inputs: the deviation channel comes from the clean series (training) or the observed one (evaluation)
        self.past = {src: np.column_stack([((d[col] - self.profile) / self.dev_scale).values, calendar]).astype(np.float32)
                     for src, col in [("clean", "traffic_clean"), ("observed", "traffic_volume")]}
        self.future = np.column_stack([prof_z, d["is_holiday"].astype(float),
                                       near_holiday(d).astype(float)]).astype(np.float32)
        self.target = {"clean": (dev_clean / self.dev_scale).values.astype(np.float32),
                       "observed": ((d["traffic_volume"] - self.profile) / self.dev_scale).values.astype(np.float32)}
        self.index = d.index

    def pos(self, ts) -> int:
        return self.index.get_loc(pd.Timestamp(ts))

    def samples(self, origins: np.ndarray, window: int, source: str):
        """X_past (n, window, channels), X_future (n, 24 * 3 + shortcut), y (n, 24) for integer origin positions.

        source = "clean" for training (inputs and targets), "observed" for validation/test.
        X_future also carries the last N_SHORTCUT deviations (known at the origin) for the dense head.
        """
        past = self.past[source]
        idx_past = origins[:, None] + np.arange(-window + 1, 1)[None, :]
        idx_fut = origins[:, None] + np.arange(1, N_OUT + 1)[None, :]
        idx_fut_c = np.minimum(idx_fut, len(self.index) - 1)      # last origins: targets beyond the data are masked later
        X_past = past[idx_past]
        X_fut = np.concatenate([self.future[idx_fut_c].reshape(len(origins), -1),
                                X_past[:, -N_SHORTCUT:, 0]], axis=1)
        y = self.target[source][idx_fut_c]
        return X_past, X_fut, y

    def train_origins(self, window: int, start=None, end=None) -> np.ndarray:
        """Origins whose window and all 24 targets lie inside [start, end] (default: whole data up to fit_end)."""
        lo = (self.pos(start) if start is not None else 0) + window - 1
        hi = self.pos(end if end is not None else self.fit_end) - N_OUT
        return np.arange(lo, hi + 1)

    def val_origins(self, start=C.VAL_START, end=C.VAL_END) -> np.ndarray:
        """Origins whose 24 targets all lie in [start, end] (for the validation loss / early stopping)."""
        return np.arange(self.pos(start) - 1, self.pos(end) - N_OUT + 1)

    def eval_origins(self, first_target, last_target) -> np.ndarray:
        """Origins needed so that every hour in [first_target, last_target] gets a 1 h, 6 h and 24 h forecast."""
        return np.arange(self.pos(first_target) - max(C.HORIZONS), self.pos(last_target))


def to_tensors(*arrays):
    return [torch.from_numpy(np.ascontiguousarray(a)).to(DEVICE) for a in arrays]


def train_model(model: nn.Module, train, val, lr: float, batch_size: int, max_epochs: int = 100, patience: int = 10,
                seed: int = 0, fixed_epochs: int | None = None, report=None, clip: float | None = None):
    """Adam + L1 loss. Early stopping on the validation loss (best weights restored) unless fixed_epochs is given.

    train / val: tuples (X_past, X_future, y) as tensors; val may be None when fixed_epochs is set.
    report(epoch, val_loss): optional callback (Optuna pruning); may raise to stop.
    clip: optional max gradient norm (used for the recurrent networks against exploding gradients).
    Returns the trained model and the history (list of dicts).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.L1Loss()
    n = len(train[0])
    best, best_state, best_epoch, history, wait = np.inf, None, 0, [], 0
    epochs = fixed_epochs if fixed_epochs is not None else max_epochs
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n)
        tr_loss = 0.0
        for i in range(0, n, batch_size):
            b = perm[i:i + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(train[0][b], train[1][b]), train[2][b])
            loss.backward()
            if clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            tr_loss += loss.item() * len(b)
        rec = {"epoch": epoch, "train_loss": tr_loss / n}
        if val is not None:
            model.eval()
            with torch.no_grad():
                rec["val_loss"] = loss_fn(model(val[0], val[1]), val[2]).item()
        history.append(rec)
        if fixed_epochs is not None:
            continue
        if report is not None:
            report(epoch, rec["val_loss"])
        if rec["val_loss"] < best - 1e-5:
            best, best_state, best_epoch, wait = rec["val_loss"], copy.deepcopy(model.state_dict()), epoch, 0
        else:
            wait += 1
            if wait >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.best_epoch = best_epoch if fixed_epochs is None else fixed_epochs
    return model, history


def predict_deviation(model: nn.Module, data: WindowData, origins: np.ndarray, window: int, batch: int = 2048) -> np.ndarray:
    """Scaled deviations (n_origins, 24) from observed inputs."""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(origins), batch):
            Xp, Xf, _ = data.samples(origins[i:i + batch], window, "observed")
            Xp, Xf = to_tensors(Xp, Xf)
            out.append(model(Xp, Xf).cpu().numpy())
    return np.concatenate(out)


def forecast_frame(dev_pred: np.ndarray, data: WindowData, origins: np.ndarray, first_target, last_target) -> pd.DataFrame:
    """Long frame (target, horizon, pred, actual) for h in C.HORIZONS, targets restricted to [first, last]."""
    rows = []
    for h in C.HORIZONS:
        tpos = origins + h
        ok = tpos < len(data.index)
        t_idx = data.index[tpos[ok]]
        pred = data.profile.values[tpos[ok]] + dev_pred[ok, h - 1] * data.dev_scale
        rows.append(pd.DataFrame({"target": t_idx, "horizon": h, "pred": np.clip(pred, 0, None)}))
    fc = pd.concat(rows, ignore_index=True)
    fc = fc[(fc["target"] >= pd.Timestamp(first_target)) & (fc["target"] <= pd.Timestamp(last_target))]
    fc["actual"] = data.d["traffic_volume"].reindex(fc["target"]).values
    return fc.reset_index(drop=True)


def val_mae(fc: pd.DataFrame) -> dict:
    return {h: C.metrics(g["actual"], g["pred"])["MAE"] for h, g in fc.groupby("horizon")}


def daytype_mae(fc: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    """MAE per horizon for workdays, non-workdays and holidays (the per-day-type check)."""
    t = pd.DatetimeIndex(fc["target"])
    kind = np.where(d["is_holiday"].reindex(t).values, "holiday",
                    np.where(d["is_workday"].reindex(t).values, "workday", "weekend"))
    return (fc.assign(kind=kind).groupby(["kind", "horizon"])
              .apply(lambda g: C.metrics(g["actual"], g["pred"])["MAE"], include_groups=False).unstack("horizon"))
