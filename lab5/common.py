"""Shared helpers for Lab 5 (time series, Metro Interstate Traffic Volume): paths, loading, hourly series, calendar."""

from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

LAB_DIR = Path(__file__).resolve().parent
RAW_DATA_PATH = LAB_DIR / "data" / "Metro_Interstate_Traffic_Volume.csv"
PROCESSED_DIR = LAB_DIR / "processed_data"
CLEAN_PATH = PROCESSED_DIR / "traffic_hourly_clean.csv"
RESULTS_DIR = LAB_DIR / "results"

TARGET = "traffic_volume"
RANDOM_STATE = 42

# Modelling period: the longest stretch after the 10-month hole (Aug 2014 - Jun 2015) with few missing hours
PERIOD_START = "2016-01-01"
PERIOD_END = "2018-09-30 23:00"

# Sensor errors found in the EDA
TEMP_MIN_PLAUSIBLE_K = 200.0  # temp == 0 K on some rows
RAIN_MAX_PLAUSIBLE_MM = 100.0  # one row with 9831 mm in one hour

NOT_A_DAY_OFF = ["State Fair"]  # labelled as holiday in the dataset, but people work

WEATHER_COLS =["temp", "rain_1h", "snow_1h", "clouds_all", "weather_main"]


def load_raw() -> pd.DataFrame:
    """Read the CSV as it is. keep_default_na=False because pandas would turn the string 'None' (holiday) into NaN."""
    df = pd.read_csv(RAW_DATA_PATH, keep_default_na=False, parse_dates=["date_time"])
    return df


def holiday_dates(raw: pd.DataFrame) -> pd.DatetimeIndex:
    """Holidays labelled in the dataset (only on the midnight row) plus US federal holidays from pandas' calendar.

    The dataset label is missing whenever the midnight hour itself is missing, so we add the federal calendar.
    "State Fair" is excluded: it is labelled in the data, but it is an event, not a day off. Traffic on those days is
    a normal workday (2018-08-23: +2 % vs. expected), so it must not count as a non-working day.
    """
    is_day_off = ~raw["holiday"].isin(["None", *NOT_A_DAY_OFF])
    labelled = pd.to_datetime(raw.loc[is_day_off, "date_time"]).dt.normalize()
    federal = USFederalHolidayCalendar().holidays(raw["date_time"].min(), raw["date_time"].max())
    return pd.DatetimeIndex(sorted(set(labelled) | set(federal)))


def build_hourly(raw: pd.DataFrame, start: str = PERIOD_START, end: str = PERIOD_END) -> pd.DataFrame:
    """Turn the raw rows into one row per hour on a regular grid.

    - duplicate timestamps (one row per weather condition) -> keep the first row; the traffic value is identical
    - sensor errors in temp / rain -> NaN, then interpolated
    - missing hours -> traffic linearly interpolated; `was_missing` and `gap_len` keep track of them
    - calendar columns: hour, dayofweek, is_holiday, is_weekend, is_workday
    """
    df = raw.drop_duplicates("date_time", keep="first").set_index("date_time").sort_index()
    df = df.loc[start:end]
    idx = pd.date_range(df.index.min(), df.index.max(), freq="h", name="date_time")
    h = df.reindex(idx)

    missing = h[TARGET].isna()
    run_id = (~missing).cumsum()
    gap_len = missing.groupby(run_id).transform("sum").where(missing, 0).astype(int)

    out = pd.DataFrame(index=idx)
    out[TARGET] = h[TARGET].astype(float).interpolate("time")
    out["was_missing"] = missing
    out["gap_len"] = gap_len

    temp = h["temp"].astype(float).mask(h["temp"] < TEMP_MIN_PLAUSIBLE_K)
    rain = h["rain_1h"].astype(float).mask(h["rain_1h"] > RAIN_MAX_PLAUSIBLE_MM)
    out["temp"] = temp.interpolate("time")
    out["rain_1h"] = rain.fillna(0.0)
    out["snow_1h"] = h["snow_1h"].astype(float).fillna(0.0)
    out["clouds_all"] = h["clouds_all"].astype(float).interpolate("time")
    out["weather_main"] = h["weather_main"].ffill()

    out = add_calendar(out, holiday_dates(raw))
    return out


def add_calendar(df: pd.DataFrame, holidays: pd.DatetimeIndex) -> pd.DataFrame:
    """Calendar features. A non-working day is a weekend day or a holiday."""
    df = df.copy()
    df["hour"] = df.index.hour
    df["dayofweek"] = df.index.dayofweek
    df["is_holiday"] = df.index.normalize().isin(holidays)
    df["is_weekend"] = df["dayofweek"] >= 5
    df["is_workday"] = ~(df["is_holiday"] | df["is_weekend"])
    return df


def robust_z(x: pd.Series) -> pd.Series:
    """(x - median) / (1.4826 * MAD): a z-score that the outliers themselves cannot inflate."""
    med = x.median()
    mad = (x - med).abs().median()
    return (x - med) / (1.4826 * mad)


def load_clean() -> pd.DataFrame:
    """The hourly series written by 01_eda.ipynb (observed + cleaned target, flags, weather, calendar)."""
    df = pd.read_csv(CLEAN_PATH, parse_dates=["date_time"], index_col="date_time")
    df.index.freq = "h"
    return df


def day_type(df: pd.DataFrame) -> pd.Series:
    """'workday' / 'non-workday' label per row (for the evaluation by day type)."""
    return pd.Series(np.where(df["is_workday"], "workday", "non-workday"), index=df.index)


# ---------------------------------------------------------------------------
# Evaluation setup (the same for all four models)
# ---------------------------------------------------------------------------

# Chronological split. Train/validation use `traffic_clean`, test is always scored on observed `traffic_volume`.
TRAIN_END = "2018-06-30 23:00"
VAL_START, VAL_END = "2018-07-01", "2018-07-31 23:00"
TEST_START, TEST_END = "2018-08-01", "2018-09-30 23:00"

HORIZONS = [1, 6, 24]  # hours ahead: a forecast for hour t is made with data up to t - h

# Test days: chosen in the EDA as normal days (no anomaly, no missing hours, little rain)
TEST_DAYS = {
    "workday": "2018-09-26",      # Wednesday
    "non-workday": "2018-09-16",  # Sunday
    "holiday (extra)": "2018-09-03",  # Labor Day: stress test, 34 % below a normal Monday
}


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train / validation / test parts of the hourly frame (chronological, no overlap)."""
    return df.loc[:TRAIN_END], df.loc[VAL_START:VAL_END], df.loc[TEST_START:TEST_END]


def day_hours(day: str) -> pd.DatetimeIndex:
    """The 24 target hours of a test day."""
    return pd.date_range(day, periods=24, freq="h")


def metrics(y_true, y_pred) -> dict:
    """MAE and RMSE in vehicles/hour, WAPE in %.

    WAPE = sum|error| / sum(actual): a relative error that stays stable at night (MAPE would explode at ~0 traffic).
    """
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true
    return {"MAE": np.mean(np.abs(err)),
            "RMSE": np.sqrt(np.mean(err ** 2)),
            "WAPE %": 100 * np.sum(np.abs(err)) / np.sum(np.abs(y_true))}


def seasonal_naive(y: pd.Series, index: pd.DatetimeIndex, lag: int = 168) -> pd.Series:
    """Baseline: the value at the same hour `lag` hours earlier (default: same hour last week).

    Valid for every horizon h <= lag, because the value it uses is already known at forecast time t - h.
    """
    return y.shift(lag).reindex(index)


# ---------------------------------------------------------------------------
# Shared modelling helpers (used by the XGBoost, CNN and LSTM notebooks)
# ---------------------------------------------------------------------------

def hour_of_week(df: pd.DataFrame) -> pd.Series:
    """0 … 167 = weekday * 24 + hour, with holidays mapped to Sunday (the EDA showed holidays look like weekends)."""
    return pd.Series(np.where(df["is_holiday"], 6, df["dayofweek"]) * 24 + df["hour"], index=df.index)


def weekly_profile(df: pd.DataFrame, end: str, col: str = "traffic_clean") -> pd.Series:
    """Mean of `col` per hour of the week, estimated on data up to `end`, mapped onto every row of df."""
    how = hour_of_week(df)
    prof = df[col].loc[:end].groupby(how.loc[:end]).mean()
    return how.map(prof).rename("profile")


def score(fc: pd.DataFrame, models: dict) -> pd.DataFrame:
    """Metrics for the three test days and the whole test period (by day type).

    fc: long frame with columns target, horizon, actual, day_type and one prediction column per model.
    models: {display name: prediction column}.
    """
    cases = [(f"{name} {day}", fc["target"].dt.normalize() == pd.Timestamp(day)) for name, day in TEST_DAYS.items()]
    cases += [(f"test period: all {t}s", fc["day_type"] == t) for t in ["workday", "non-workday"]]
    rows = []
    for case, mask in cases:
        for h, g in fc[mask].groupby("horizon"):
            for model, col in models.items():
                rows.append({"case": case, "horizon": f"{h} h", "model": model, **metrics(g["actual"], g[col])})
    return pd.DataFrame(rows)


def metrics_table(results: pd.DataFrame, models: list[str], metric_names=("MAE", "RMSE", "WAPE %")):
    """Wide table: rows = case × horizon, columns = metric × model."""
    t = results.pivot_table(index=["case", "horizon"], columns="model", values=list(metric_names), sort=False)
    return t[[(m, mod) for m in metric_names for mod in models]]


def plot_test_days(fc: pd.DataFrame, lines: dict, title: str = ""):
    """3 × 3 grid: test days (rows) × horizons (columns). lines: {label: (column, color, linestyle)}."""
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 3, figsize=(15, 10), sharey="row")
    first_model = next(iter(lines.values()))[0]
    for r, (name, day) in enumerate(TEST_DAYS.items()):
        for c, h in enumerate(HORIZONS):
            ax = axes[r, c]
            g = fc[(fc["target"].dt.normalize() == pd.Timestamp(day)) & (fc["horizon"] == h)]
            ax.plot(g["target"], g["actual"], color="black", lw=1.8, label="actual")
            for label, (col, color, ls) in lines.items():
                ax.plot(g["target"], g[col], color=color, lw=1.8 if ls == "-" else 1.2, ls=ls, label=label)
            ax.set_title(f"{name} {day} · {h} h ahead · MAE {metrics(g['actual'], g[first_model])['MAE']:.0f}", fontsize=10)
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%H"))
            if c == 0:
                ax.set_ylabel("vehicles / hour")
    axes[0, 0].legend(loc="upper left", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("hour of day")
    if title:
        fig.suptitle(title, y=1.0)
    plt.tight_layout()
    plt.show()
