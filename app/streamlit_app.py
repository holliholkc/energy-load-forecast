"""
Streamlit demo: day-ahead hourly load forecast for 5 grid operators
(PJM East + Germany, France, Spain, Great Britain).

Loads precomputed test-period predictions (run ``python -m src.train``
first), lets the user pick an operator and any day in its test range,
and compares the 24-hour forecast profile against the actual load.
"""

from __future__ import annotations

import json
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

REGION_FLAGS = {
    "PJME": "🇺🇸", "DE": "🇩🇪", "FR": "🇫🇷", "ES": "🇪🇸", "GB": "🇬🇧",
    "RU": "🇷🇺",
}


@st.cache_data
def load_metrics() -> dict:
    with open(REPORTS_DIR / "metrics.json", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_predictions(region: str) -> pd.DataFrame:
    return pd.read_csv(
        REPORTS_DIR / f"test_predictions_{region}.csv", parse_dates=["datetime"]
    )


def main() -> None:
    st.set_page_config(page_title="Energy Load Forecast", page_icon="⚡",
                       layout="wide")
    st.title("⚡ Day-ahead прогноз энергопотребления")
    st.caption(
        "Один пайплайн — шесть энергосистем: ЕЭС России, Германия, "
        "Испания, Франция, PJM East (США), Великобритания. Только "
        "признаки, доступные на момент прогноза: лаги ≥ 24 ч и календарь."
    )

    if not (REPORTS_DIR / "metrics.json").exists():
        st.error("Артефакты не найдены. Сначала запустите: `python -m src.train`")
        st.stop()

    metrics = load_metrics()

    # regions ranked from the most predictable to the hardest
    regions_ranked = sorted(
        metrics, key=lambda r: metrics[r]["results"]["xgboost"]["mape_pct"]
    )
    region = st.selectbox(
        "Энергосистема (от самой предсказуемой к самой сложной)",
        options=regions_ranked,
        format_func=lambda r: (
            f"{REGION_FLAGS.get(r, '')} {r} — {metrics[r]['name']}"
            f" · XGBoost MAPE {metrics[r]['results']['xgboost']['mape_pct']:.2f}%"
        ),
    )
    info = metrics[region]
    preds = load_predictions(region)

    # --- summary table -----------------------------------------------------
    period = info["test_period"]
    st.subheader(
        f"Метрики: {info['name']} "
        f"({period['start'][:10]} — {period['end'][:10]}, "
        f"{period['n_hours']:,} часов)"
    )
    rows = []
    for key, label in MODEL_LABELS.items():
        m = info["results"][key]
        rows.append({
            "Модель": label,
            "MAE, МВт": round(m["mae_mw"]),
            "RMSE, МВт": round(m["rmse_mw"]),
            "MAPE, %": round(m["mape_pct"], 2),
            "R²": round(m["r2"], 3),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    best = info["results"]["xgboost"]
    naive = info["results"]["persistence_24h"]
    gain = (naive["mae_mw"] - best["mae_mw"]) / naive["mae_mw"] * 100
    st.success(
        f"XGBoost снижает MAE на **{gain:.0f}%** относительно наивного "
        f"прогноза — нагрузка энергосистемы предсказуема: у неё сильная "
        f"суточная и недельная сезонность."
    )

    if "covid_impact" in info:
        c = info["covid_impact"]
        st.warning(
            f"**Эффект COVID-19:** весной 2020 (15.03–31.05, локдауны) MAE "
            f"XGBoost — {c['xgboost_mae_covid_spring_2020']:,.0f} МВт против "
            f"{c['xgboost_mae_rest_of_test']:,.0f} МВт на остальном тесте. "
            f"Модель, обученная на «нормальном» прошлом, не могла предвидеть "
            f"структурный сдвиг потребления."
        )

    # --- day picker -----------------------------------------------------------
    st.subheader("Профиль нагрузки на выбранные сутки")
    min_d = preds["datetime"].min().date()
    max_d = preds["datetime"].max().date()
    default_day = pd.Timestamp(info["test_period"]["start"]).date() + pd.Timedelta(
        days=200).to_pytimedelta()
    if not (min_d <= default_day <= max_d):
        default_day = min_d
    picked = st.date_input(
        "Дата (из тестового периода)",
        value=default_day,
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
    chart = day[chart_cols].rename(columns={"load_mw": "Факт", **MODEL_LABELS})
    st.line_chart(chart)

    cols = st.columns(len(models)) if models else []
    for col, model in zip(cols, models):
        mae = (day[model] - day["load_mw"]).abs().mean()
        col.metric(MODEL_LABELS[model], f"MAE {mae:,.0f} МВт")

    # --- dynamic error analysis ----------------------------------------------
    # computed live from test predictions: reacts to the picked date
    # and the selected models (the old version showed static PNGs)
    st.subheader("Анализ ошибок")
    model_cols = models if models else ["xgboost"]
    rename = {"load_mw": "Факт", **MODEL_LABELS}

    tab_week, tab_hour, tab_month = st.tabs([
        "Неделя вокруг выбранной даты",
        "MAE по часам суток",
        "MAE по месяцам",
    ])

    with tab_week:
        week_lo = pd.Timestamp(picked) - pd.Timedelta(days=3)
        week_hi = pd.Timestamp(picked) + pd.Timedelta(days=4)
        wmask = (preds["datetime"] >= week_lo) & (preds["datetime"] < week_hi)
        week_df = preds.loc[wmask].set_index("datetime")[["load_mw", *model_cols]]
        st.line_chart(week_df.rename(columns=rename))
        st.caption(
            "Окно ±3 дня вокруг даты, выбранной выше: видно суточный цикл "
            "и провал выходных."
        )

    with tab_hour:
        hours = preds["datetime"].dt.hour
        by_hour = pd.DataFrame({
            rename[m]: (preds[m] - preds["load_mw"]).abs().groupby(hours).mean()
            for m in model_cols
        })
        by_hour.index.name = "Час (локальное время)"
        st.line_chart(by_hour)
        st.caption(
            "Средняя абсолютная ошибка каждого часа суток за весь тестовый "
            "период. Утренний и вечерний подъёмы нагрузки обычно самые "
            "трудные для прогноза."
        )

    with tab_month:
        months = preds["datetime"].dt.strftime("%Y-%m")
        by_month = pd.DataFrame({
            rename[m]: (preds[m] - preds["load_mw"]).abs().groupby(months).mean()
            for m in model_cols
        })
        st.bar_chart(by_month)
        st.caption(
            "MAE по месяцам теста — сезонность ошибки: зима обычно хуже "
            "лета. Для европейских систем виден всплеск COVID-весны 2020."
        )


if __name__ == "__main__":
    main()
