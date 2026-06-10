"""
Streamlit demo: day-ahead hourly load forecast, PJME region.

Loads precomputed test-period predictions (run ``python -m src.train``
first), lets the user pick any day in the test range and compare the
24-hour forecast profile against the actual load.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"

MODEL_LABELS = {
    "persistence_24h": "Persistence-24h (naive)",
    "persistence_168h": "Persistence-168h",
    "ridge": "Ridge",
    "xgboost": "XGBoost",
}


@st.cache_data
def load_artifacts() -> tuple[dict, pd.DataFrame]:
    with open(REPORTS_DIR / "metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)
    preds = pd.read_csv(REPORTS_DIR / "test_predictions.csv",
                        parse_dates=["datetime"])
    return metrics, preds


def main() -> None:
    st.set_page_config(page_title="Energy Load Forecast", page_icon="⚡",
                       layout="wide")
    st.title("⚡ Day-ahead прогноз энергопотребления (PJM East)")
    st.caption(
        "Почасовой прогноз нагрузки на сутки вперёд. Только признаки, "
        "доступные на момент прогноза: лаги ≥ 24 ч и календарь."
    )

    if not (REPORTS_DIR / "metrics.json").exists():
        st.error("Артефакты не найдены. Сначала запустите: `python -m src.train`")
        st.stop()

    metrics, preds = load_artifacts()

    # --- summary table -----------------------------------------------------
    st.subheader("Метрики на тестовом периоде (2017-01 — 2018-08)")
    rows = []
    for key, label in MODEL_LABELS.items():
        m = metrics["results"][key]
        rows.append({
            "Модель": label,
            "MAE, МВт": round(m["mae_mw"]),
            "RMSE, МВт": round(m["rmse_mw"]),
            "MAPE, %": round(m["mape_pct"], 2),
            "R²": round(m["r2"], 3),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    best = metrics["results"]["xgboost"]
    naive = metrics["results"]["persistence_24h"]
    gain = (naive["mae_mw"] - best["mae_mw"]) / naive["mae_mw"] * 100
    st.success(
        f"XGBoost снижает MAE на **{gain:.0f}%** относительно наивного прогноза "
        f"— в отличие от дневных котировок акций, нагрузка энергосистемы "
        f"предсказуема: у неё сильная суточная и недельная сезонность."
    )

    # --- day picker -----------------------------------------------------------
    st.subheader("Профиль нагрузки на выбранные сутки")
    min_d = preds["datetime"].min().date()
    max_d = preds["datetime"].max().date()
    picked = st.date_input(
        "Дата (из тестового периода)",
        value=date(2017, 7, 19),
        min_value=min_d,
        max_value=max_d,
    )

    day = preds[preds["datetime"].dt.date == picked].set_index("datetime")
    if day.empty:
        st.warning("На эту дату данных нет — выберите другую.")
        st.stop()

    models = st.multiselect(
        "Модели",
        options=list(MODEL_LABELS),
        default=["xgboost", "persistence_24h"],
        format_func=MODEL_LABELS.get,
    )

    chart_cols = ["load_mw"] + models
    chart = day[chart_cols].rename(
        columns={"load_mw": "Факт", **MODEL_LABELS})
    st.line_chart(chart)

    # daily errors
    cols = st.columns(len(models)) if models else []
    for col, model in zip(cols, models):
        mae = (day[model] - day["load_mw"]).abs().mean()
        col.metric(MODEL_LABELS[model], f"MAE {mae:,.0f} МВт")

    # --- static charts ------------------------------------------------------
    with st.expander("Типичные недели и анализ ошибок"):
        st.image(str(REPORTS_DIR / "sample_weeks.png"))
        st.image(str(REPORTS_DIR / "mae_by_hour.png"))
        st.image(str(REPORTS_DIR / "feature_importance.png"))


if __name__ == "__main__":
    main()
