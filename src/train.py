"""
Train and evaluate day-ahead load forecasting models.

Models compared:

* **Persistence-24** — tomorrow's hour h = today's hour h. The simplest
  honest baseline.
* **Persistence-168** — same hour one week ago. Captures the weekly
  cycle (weekday vs weekend).
* **Ridge regression** — linear model over the engineered features.
* **XGBoost** — gradient boosting, the industry workhorse for tabular
  load forecasting.

Run from the project root::

    python -m src.train

Produces models/*.joblib|json, reports/metrics.json and three charts.
"""

from __future__ import annotations

import json
import shutil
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
    DEFAULT_CSV,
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


def ensure_data() -> None:
    """Copy the CSV from the kagglehub cache if data/ is empty."""
    if DEFAULT_CSV.exists():
        return
    try:
        import kagglehub

        cache = Path(kagglehub.dataset_download("robikscube/hourly-energy-consumption"))
        shutil.copy2(cache / "PJME_hourly.csv", DEFAULT_CSV)
        print(f"Dataset copied to {DEFAULT_CSV}")
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "data/PJME_hourly.csv not found and kagglehub download failed. "
            "Download it manually from "
            "https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption"
        ) from exc


def main() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    ensure_data()

    print("Loading and engineering features ...")
    df = add_features(load_series())
    train, test = chronological_split(df)
    feats = feature_columns(df)
    print(f"  rows: train={len(train)}, test={len(test)}; features: {len(feats)}")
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
    print("\nTraining Ridge ...")
    scaler = StandardScaler().fit(X_train)
    ridge = Ridge(alpha=1.0, random_state=SEED)
    ridge.fit(scaler.transform(X_train), y_train)
    pred = ridge.predict(scaler.transform(X_test))
    results["ridge"] = metrics_dict(y_test, pred)
    predictions["ridge"] = pred

    # --- XGBoost ------------------------------------------------------------
    print("Training XGBoost ...")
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

    # --- report -------------------------------------------------------------
    print(f"\n{'Model':<18} {'MAE, MW':>9} {'RMSE, MW':>9} {'MAPE, %':>8} {'R2':>7}")
    for name, m in results.items():
        print(f"{name:<18} {m['mae_mw']:>9.0f} {m['rmse_mw']:>9.0f} "
              f"{m['mape_pct']:>8.2f} {m['r2']:>7.4f}")

    # --- save artifacts -------------------------------------------------------
    joblib.dump({"scaler": scaler, "model": ridge}, MODELS_DIR / "ridge.joblib")
    model.save_model(MODELS_DIR / "xgboost.json")
    with open(MODELS_DIR / "features.json", "w", encoding="utf-8") as f:
        json.dump(feats, f, indent=2)

    test_out = test[["datetime", TARGET]].copy()
    for name, pred in predictions.items():
        test_out[name] = pred
    test_out.to_csv(REPORTS_DIR / "test_predictions.csv", index=False)

    with open(REPORTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "task": "day-ahead hourly load forecast, PJME region",
                "test_period": {
                    "start": str(test["datetime"].min()),
                    "end": str(test["datetime"].max()),
                    "n_hours": int(len(test)),
                },
                "results": results,
            },
            f, ensure_ascii=False, indent=2,
        )

    # --- charts ----------------------------------------------------------------
    # 1. Sample summer week + winter week
    fig, axes = plt.subplots(2, 1, figsize=(13, 8))
    for ax, (start, title) in zip(axes, [
        ("2017-07-17", "Летняя неделя (пик кондиционирования)"),
        ("2018-01-15", "Зимняя неделя"),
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
    plt.savefig(REPORTS_DIR / "sample_weeks.png", dpi=120)
    plt.close(fig)

    # 2. MAE by hour of day
    test_out["hour"] = test_out["datetime"].dt.hour
    fig, ax = plt.subplots(figsize=(11, 5))
    for name in ["persistence_24h", "ridge", "xgboost"]:
        by_hour = (test_out[name] - test_out[TARGET]).abs().groupby(
            test_out["hour"]).mean()
        ax.plot(by_hour.index, by_hour.values, marker="o", label=name)
    ax.set_title("MAE по часам суток (тестовый период)")
    ax.set_xlabel("Час")
    ax.set_ylabel("MAE, МВт")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "mae_by_hour.png", dpi=120)
    plt.close(fig)

    # 3. Feature importance (XGBoost gain)
    importance = pd.Series(
        model.feature_importances_, index=feats
    ).sort_values(ascending=True).tail(12)
    fig, ax = plt.subplots(figsize=(9, 5))
    importance.plot.barh(ax=ax)
    ax.set_title("XGBoost: важность признаков")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "feature_importance.png", dpi=120)
    plt.close(fig)

    print(f"\nArtifacts -> {MODELS_DIR} and {REPORTS_DIR}")


if __name__ == "__main__":
    main()
