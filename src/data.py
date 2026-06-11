"""
Data loading and feature engineering for day-ahead load forecasting.

Supported grid operators / regions
----------------------------------
* ``PJME``  — PJM East, USA (Kaggle, robikscube/hourly-energy-consumption)
* ``DE``    — Germany   (ENTSO-E via Open Power System Data)
* ``FR``    — France    (ENTSO-E via OPSD)
* ``ES``    — Spain     (ENTSO-E via OPSD)
* ``GB``    — Great Britain (ENTSO-E via OPSD)

European data comes from the OPSD ``time_series_60min`` package — a
single CSV with all countries. On first use it is downloaded once
(~190 MB), filtered down to the load columns (~a few MB) and cached in
``data/opsd_load_filtered.csv``.

Timestamps are converted to LOCAL time per region before computing
calendar features: the daily load cycle follows local clocks, not UTC.

Task formulation (same for every region)
----------------------------------------
At the end of day D the operator forecasts the load for every hour of
day D+1, so nothing fresher than a 24-hour lag is allowed as a feature:

* lag features: load at t-24h, t-48h, t-72h, t-168h
* rolling statistics over windows that END at t-24h
* calendar features (hour, day of week, month) — known in advance

Violating this constraint (e.g. a 1-hour lag) would make the metrics
look better while making the model useless in production.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

TARGET = "load_mw"
LAGS_H = [24, 48, 72, 168]
ROLL_WINDOWS_H = [24, 168]

OPSD_URL = (
    "https://data.open-power-system-data.org/time_series/"
    "2020-10-06/time_series_60min_singleindex.csv"
)
OPSD_CACHE = DATA_DIR / "opsd_load_filtered.csv"

REGIONS: dict[str, dict[str, Any]] = {
    "PJME": {
        "name": "PJM East (США)",
        "source": "kaggle",
        "test_start": "2017-01-01",
        "sample_weeks": ("2017-07-17", "2018-01-15"),
    },
    "DE": {
        "name": "Германия",
        "source": "opsd",
        "column": "DE_load_actual_entsoe_transparency",
        "tz": "Europe/Berlin",
        "test_start": "2019-10-01",
        "sample_weeks": ("2020-07-13", "2020-01-13"),
    },
    "FR": {
        "name": "Франция",
        "source": "opsd",
        "column": "FR_load_actual_entsoe_transparency",
        "tz": "Europe/Paris",
        "test_start": "2019-10-01",
        "sample_weeks": ("2020-07-13", "2020-01-13"),
    },
    "ES": {
        "name": "Испания",
        "source": "opsd",
        "column": "ES_load_actual_entsoe_transparency",
        "tz": "Europe/Madrid",
        "test_start": "2019-10-01",
        "sample_weeks": ("2020-07-13", "2020-01-13"),
    },
    "GB": {
        "name": "Великобритания",
        "source": "opsd",
        "column": "GB_GBN_load_actual_entsoe_transparency",
        "tz": "Europe/London",
        "test_start": "2019-10-01",
        "sample_weeks": ("2020-07-13", "2020-01-13"),
    },
    "RU": {
        "name": "ЕЭС России",
        "source": "so_ups",
        "test_start": "2025-06-01",
        "sample_weeks": ("2025-07-14", "2026-01-12"),
    },
}


# --------------------------------------------------------------------------
# Source-specific loaders
# --------------------------------------------------------------------------

def _load_pjme() -> pd.DataFrame:
    """PJME from the Kaggle dataset (auto-download via kagglehub)."""
    csv_path = DATA_DIR / "PJME_hourly.csv"
    if not csv_path.exists():
        import shutil

        import kagglehub

        cache = Path(kagglehub.dataset_download(
            "robikscube/hourly-energy-consumption"))
        DATA_DIR.mkdir(exist_ok=True)
        shutil.copy2(cache / "PJME_hourly.csv", csv_path)

    df = pd.read_csv(csv_path)
    df = df.rename(columns={df.columns[0]: "datetime", df.columns[1]: TARGET})
    df["datetime"] = pd.to_datetime(df["datetime"])
    return df


def _ensure_opsd_cache() -> None:
    """Download the OPSD 60-min package once, keep only load columns."""
    if OPSD_CACHE.exists():
        return
    DATA_DIR.mkdir(exist_ok=True)
    print(f"Downloading OPSD time series (~190 MB, one time) ...\n  {OPSD_URL}")
    df = pd.read_csv(
        OPSD_URL,
        usecols=lambda c: c == "utc_timestamp"
        or c.endswith("_load_actual_entsoe_transparency"),
        low_memory=False,
    )
    df.to_csv(OPSD_CACHE, index=False)
    print(f"  cached -> {OPSD_CACHE} ({OPSD_CACHE.stat().st_size // 1024} KB)")


def _load_opsd(column: str, tz: str) -> pd.DataFrame:
    """One country's load series from the cached OPSD file, in local time."""
    _ensure_opsd_cache()
    df = pd.read_csv(OPSD_CACHE, usecols=["utc_timestamp", column])
    df = df.rename(columns={column: TARGET})
    ts = pd.to_datetime(df["utc_timestamp"], utc=True)
    # local clock drives the daily cycle; drop tz info after conversion
    df["datetime"] = ts.dt.tz_convert(tz).dt.tz_localize(None)
    return df[["datetime", TARGET]]


def _load_ru() -> pd.DataFrame:
    """UES of Russia load, scraped from so-ups.ru (see src/fetch_ru.py).

    Timestamps are Moscow time already (no DST in Russia since 2014),
    so no timezone conversion is needed.
    """
    csv_path = DATA_DIR / "ru_load.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            "data/ru_load.csv not found. Collect it first with:\n"
            "    python -m src.fetch_ru"
        )
    df = pd.read_csv(csv_path, parse_dates=["datetime"])
    return df[["datetime", "load_mw"]]


def load_series(region: str = "PJME") -> pd.DataFrame:
    """Load a clean, sorted, deduplicated hourly series for a region."""
    cfg = REGIONS[region]
    if cfg["source"] == "kaggle":
        df = _load_pjme()
    elif cfg["source"] == "so_ups":
        df = _load_ru()
    else:
        df = _load_opsd(cfg["column"], cfg["tz"])
    df = (
        df.dropna()
        .drop_duplicates(subset="datetime", keep="last")
        .sort_values("datetime")
        .reset_index(drop=True)
    )
    return df


# --------------------------------------------------------------------------
# Features and split (region-independent)
# --------------------------------------------------------------------------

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
    df: pd.DataFrame, test_start: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train strictly before ``test_start``, test from it onward."""
    cutoff = pd.Timestamp(test_start)
    train = df[df["datetime"] < cutoff].reset_index(drop=True)
    test = df[df["datetime"] >= cutoff].reset_index(drop=True)
    return train, test
