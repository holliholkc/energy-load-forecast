"""
Data loading and feature engineering for day-ahead load forecasting.

Task formulation
----------------
At the end of day D the grid operator forecasts the load for every hour
of day D+1. This puts a hard constraint on the features: when predicting
hour ``t`` of tomorrow, ONLY data observed up to the end of today may be
used. We enforce this by allowing nothing more recent than a 24-hour lag:

* lag features: load at t-24h, t-48h, t-72h, t-168h (same hour last week)
* rolling statistics computed over windows that END at t-24h
* calendar features (hour, day of week, month) — known in advance

Violating this constraint (e.g. using a 1-hour lag) would make the
metrics look better while making the model useless in production —
the classic time-series leakage mistake.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = ROOT / "data" / "PJME_hourly.csv"

TARGET = "load_mw"
TEST_START = "2017-01-01"  # ~1.5 years of test data (dataset ends 2018-08)

LAGS_H = [24, 48, 72, 168]
ROLL_WINDOWS_H = [24, 168]


def load_series(csv_path: Path = DEFAULT_CSV) -> pd.DataFrame:
    """Load the PJM hourly CSV into a clean, sorted, deduplicated frame."""
    df = pd.read_csv(csv_path)
    dt_col, load_col = df.columns[0], df.columns[1]
    df = df.rename(columns={dt_col: "datetime", load_col: TARGET})
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = (
        df.dropna()
        .drop_duplicates(subset="datetime", keep="last")
        .sort_values("datetime")
        .reset_index(drop=True)
    )
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add leakage-free lag, rolling and calendar features."""
    out = df.copy()

    # --- calendar (known in advance for any future hour) -----------------
    dt = out["datetime"].dt
    out["hour"] = dt.hour
    out["dow"] = dt.dayofweek
    out["month"] = dt.month
    out["is_weekend"] = (dt.dayofweek >= 5).astype(int)
    # cyclic encoding so 23:00 and 00:00 are close
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["dow_sin"] = np.sin(2 * np.pi * out["dow"] / 7)
    out["dow_cos"] = np.cos(2 * np.pi * out["dow"] / 7)

    # --- lags (all >= 24h: available at day-ahead forecast time) ---------
    for lag in LAGS_H:
        out[f"lag_{lag}h"] = out[TARGET].shift(lag)

    # --- rolling stats over windows ending at t-24h -----------------------
    shifted = out[TARGET].shift(24)
    for window in ROLL_WINDOWS_H:
        out[f"roll_mean_{window}h"] = shifted.rolling(window).mean()
        out[f"roll_std_{window}h"] = shifted.rolling(window).std()

    return out.dropna().reset_index(drop=True)


def feature_columns(df: pd.DataFrame) -> list[str]:
    exclude = {"datetime", TARGET, "hour", "dow"}  # raw hour/dow replaced by sin/cos
    return [c for c in df.columns if c not in exclude]


def chronological_split(
    df: pd.DataFrame, test_start: str = TEST_START
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train strictly before ``test_start``, test from it onward."""
    cutoff = pd.Timestamp(test_start)
    train = df[df["datetime"] < cutoff].reset_index(drop=True)
    test = df[df["datetime"] >= cutoff].reset_index(drop=True)
    return train, test
