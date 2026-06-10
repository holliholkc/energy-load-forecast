"""
Train and evaluate day-ahead load forecasting models for one or all
supported grid operators (PJM East + 4 European TSOs).

Models compared per region:

* **Persistence-24** — tomorrow's hour h = today's hour h.
* **Persistence-168** — same hour one week ago.
* **Ridge regression** — linear model over the engineered features.
* **XGBoost** — gradient boosting, the industry workhorse.

Run from the project root::

    python -m src.train                # all regions
    python -m src.train --region DE    # one region

Artifacts per region: models/<REG>_*.{joblib,json},
reports/test_predictions_<REG>.csv, reports/sample_weeks_<REG>.png,
reports/mae_by_hour_<REG>.png. Shared: reports/metrics.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from src.data import (
    REGIONS,
    TARGET,
    add_features,
    chronological_split,
    feature_columns,
    load_series,
)

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
SEED = 42


def metrics_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae_mw": float(mean_absolute_error(y_true, y_pred)),
        "rmse_mw": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mape_pct": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100),
        "r2": float(r2_score(y_true, y_pred)),
    }


def train_region(region: str) -> dict:
    cfg = REGIONS[region]
    print(f"\n{'=' * 64}\nRegion: {region} — {cfg['name']}\n{'=' * 64}")

    df = add_features(load_series(region))
    train, test = chronological_split(df, cfg["test_start"])
    feats = feature_columns(df)
    print(f"  rows: train={len(train)}, test={len(test)}")
    print(f"  train: {train['datetime'].min()} .. {train['datetime'].max()}")
    print(f"  test:  {test['datetime'].min()} .. {test['datetime'].max()}")

    X_train, y_train = train[feats].to_numpy(), train[TARGET].to_numpy()
    X_test, y_test = test[feats].to_numpy(), test[TARGET].to_numpy()

    results: dict[str, dict[str, float]] = {}
    predictions: dict[str, np.ndarray] = {}

    # --- baselines --------------------------------------------------------
    for lag, name in [(24, "persistence_24h"), (168, "persistence_168h")]:
        pred = test[f"lag_{lag}h"].to_numpy()
        results[name] = metrics_dict(y_test, pred)
        predictions[name] = pred

    # --- Ridge -------------------------------------------------------------
    scaler = StandardScaler().fit(X_train)
    ridge = Ridge(alpha=1.0, random_state=SEED)
    ridge.fit(scaler.transform(X_train), y_train)
    pred = ridge.predict(scaler.transform(X_test))
    results["ridge"] = metrics_dict(y_test, pred)
    predictions["ridge"] = pred

    # --- XGBoost ------------------------------------------------------------
    model = xgb.XGBRegressor(
        objective="reg:squarederror",
        n_estimators=600,
        max_depth=7,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=SEED,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    results["xgboost"] = metrics_dict(y_test, pred)
    predictions["xgboost"] = pred

    print(f"\n  {'Model':<18} {'MAE, MW':>9} {'RMSE, MW':>9} {'MAPE, %':>8} {'R2':>7}")
    for name, m in results.items():
        print(f"  {name:<18} {m['mae_mw']:>9.0f} {m['rmse_mw']:>9.0f} "
              f"{m['mape_pct']:>8.2f} {m['r2']:>7.4f}")

    # --- COVID note for European regions (test includes spring 2020) ------
    extras: dict[str, float] = {}
    if region != "PJME":
        err = np.abs(predictions["xgboost"] - y_test)
        dt = test["datetime"]
        covid = (dt >= "2020-03-15") & (dt < "2020-06-01")
        if covid.any():
            extras["xgboost_mae_covid_spring_2020"] = float(err[covid].mean())
            extras["xgboost_mae_rest_of_test"] = float(err[~covid].mean())
            print(f"  COVID spring 2020: XGBoost MAE "
                  f"{extras['xgboost_mae_covid_spring_2020']:.0f} MW vs "
                  f"{extras['xgboost_mae_rest_of_test']:.0f} MW on the rest")

    # --- save artifacts -------------------------------------------------------
    joblib.dump({"scaler": scaler, "model": ridge},
                MODELS_DIR / f"{region}_ridge.joblib")
    model.save_model(MODELS_DIR / f"{region}_xgboost.json")

    test_out = test[["datetime", TARGET]].copy()
    for name, pred in predictions.items():
        test_out[name] = pred
    test_out.to_csv(REPORTS_DIR / f"test_predictions_{region}.csv", index=False)

    plot_region(region, cfg, test_out)

    return {
        "name": cfg["name"],
        "test_period": {
            "start": str(test["datetime"].min()),
            "end": str(test["datetime"].max()),
            "n_hours": int(len(test)),
        },
        "results": results,
        **({"covid_impact": extras} if extras else {}),
    }


def plot_region(region: str, cfg: dict, test_out: pd.DataFrame) -> None:
    # 1. Sample summer + winter weeks
    summer, winter = cfg["sample_weeks"]
    fig, axes = plt.subplots(2, 1, figsize=(13, 8))
    for ax, (start, title) in zip(axes, [
        (summer, f"{cfg['name']}: летняя неделя"),
        (winter, f"{cfg['name']}: зимняя неделя"),
    ]):
        lo = pd.Timestamp(start)
        hi = lo + pd.Timedelta(days=7)
        m = (test_out["datetime"] >= lo) & (test_out["datetime"] < hi)
        sl = test_out[m]
        ax.plot(sl["datetime"], sl[TARGET], label="Факт", color="black", lw=1.5)
        ax.plot(sl["datetime"], sl["xgboost"], label="XGBoost", alpha=0.9)
        ax.plot(sl["datetime"], sl["persistence_24h"], label="Persistence-24h",
                alpha=0.6, ls=":")
        ax.set_title(title)
        ax.set_ylabel("Нагрузка, МВт")
        ax.legend()
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / f"sample_weeks_{region}.png", dpi=120)
    plt.close(fig)

    # 2. MAE by hour of day
    hours = test_out["datetime"].dt.hour
    fig, ax = plt.subplots(figsize=(11, 5))
    for name in ["persistence_24h", "ridge", "xgboost"]:
        by_hour = (test_out[name] - test_out[TARGET]).abs().groupby(hours).mean()
        ax.plot(by_hour.index, by_hour.values, marker="o", label=name)
    ax.set_title(f"{cfg['name']}: MAE по часам суток")
    ax.set_xlabel("Час (локальное время)")
    ax.set_ylabel("MAE, МВт")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / f"mae_by_hour_{region}.png", dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", choices=[*REGIONS, "all"], default="all")
    args = parser.parse_args()

    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    regions = list(REGIONS) if args.region == "all" else [args.region]

    metrics_path = REPORTS_DIR / "metrics.json"
    all_metrics: dict = {}
    if metrics_path.exists():
        with open(metrics_path, encoding="utf-8") as f:
            all_metrics = json.load(f)

    for region in regions:
        all_metrics[region] = train_region(region)

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, ensure_ascii=False, indent=2)
    print(f"\nMetrics for {len(all_metrics)} region(s) -> {metrics_path}")


if __name__ == "__main__":
    main()
