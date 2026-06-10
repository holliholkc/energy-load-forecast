# ⚡ Energy Load Forecast

> Day-ahead hourly load forecasting for five power grids: PJM East (US),
> Germany, France, Spain, Great Britain. One pipeline, XGBoost vs naive
> baselines — and here, unlike with stocks, ML wins.

[Русская версия →](README.md)

---

## Task

The daily routine of every grid operator: at the end of day D, forecast
the load for every hour of day D+1. Accuracy translates directly into
money — it determines how much generation to contract.

**Honest setup.** When predicting hour `t` of tomorrow, only information
available today may be used. Hence no feature is fresher than a 24-hour
lag: lags of 24/48/72/168 h, rolling statistics over windows ending at
`t−24h`, and calendar features (hour, day of week, month — known in
advance). A 1-hour lag would make the metrics prettier and the model
useless in production.

## Results

The same pipeline is trained on five power systems. Tests are strictly
out-of-time: PJME — 2017-01…2018-08, Europe — 2019-10…2020-09
(including the COVID spring, see below).

| Region | Naive-24h MAPE | Ridge MAPE | **XGBoost MAPE** | MAE cut vs naive |
|---|---|---|---|---|
| 🇺🇸 PJM East | 7.32% | 6.32% | **5.99%** | −18% |
| 🇩🇪 Germany | 7.75% | 4.14% | **2.88%** | **−64%** |
| 🇫🇷 France | 5.58% | 4.07% | **3.74%** | −34% |
| 🇪🇸 Spain | 5.98% | 3.72% | **3.21%** | −49% |
| 🇬🇧 Great Britain | 7.23% | **6.00%** | 6.30% | −16% |

Full metrics (MAE/RMSE/MAPE/R² for all models) live in
[reports/metrics.json](reports/metrics.json).

**Findings more interesting than the averages:**

* **Germany is the most predictable grid** (MAPE 2.88%): a rigid
  industrial weekly rhythm. Notably, persistence-168h ("same as last
  week", 4.57%) beats persistence-24h (7.75%) there — the only region
  where the weekly cycle matters more than the daily one.
* **In Great Britain Ridge beat XGBoost** (6.00% vs 6.30%). This
  happens: with strong weather dependence and no weather features, a
  linear model overfits spurious patterns less. Boosting doesn't always
  win — always check.
* **COVID-19 as a stress test.** Spring 2020 (Mar 15 – May 31,
  lockdowns) falls inside the European test period. XGBoost MAE vs the
  rest of the test: Spain — 1297 MW vs 699 (+86%), France — 2820 vs
  1613 (+75%), Germany — 2019 vs 1316 (+53%), GB — 2189 vs 1676 (+31%).
  A model trained on a "normal" past cannot anticipate a structural
  demand shift — and an honest test should include such periods, not
  cut them out.

![Sample weeks, Germany](reports/sample_weeks_DE.png)

### Why ML works here (and doesn't on stocks)

A sibling project
([amazon-stock-forecast](https://github.com/holliholkc/amazon-stock-forecast))
applied the same methodology to daily stock prices — and there the naive
baseline beat both LSTM and XGBoost. The difference is the nature of the
signal:

* **Stock prices** ≈ a random walk: all available information is already
  priced in, so there is almost nothing left to predict.
* **Grid load** is a physical process with strong daily and weekly
  seasonality: people wake up, factories run, air conditioners switch on
  in the heat. The signal exists — and the model extracts it.

Knowing how to tell one case from the other is the core skill of applying
ML to time series.

### Error analysis

* Summer load profiles are smooth and the model fits almost perfectly;
  winter load is more chaotic (heating, weather) and contributes most of
  the error.
* The main untapped reserve is **weather data**: temperature is the
  dominant load driver. Industrial day-ahead systems with weather
  features reach 1–2% MAPE.
* Per-region MAE-by-hour and sample-week charts:
  `reports/mae_by_hour_<region>.png`, `reports/sample_weeks_<region>.png`.

## Data

* **PJM East:** [Hourly Energy Consumption](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption)
  (Kaggle) — hourly PJM Interconnection consumption, 145k hours,
  2002–2018. Auto-downloaded via kagglehub.
* **Europe (DE, FR, ES, GB):** [Open Power System Data — Time Series](https://data.open-power-system-data.org/time_series/)
  — aggregated ENTSO-E Transparency Platform data, hourly load
  2015–2020. On first run the full package (~190 MB) is downloaded,
  filtered to load columns and cached (~20 MB). Timestamps are converted
  to each grid's local time — the daily cycle follows local clocks,
  not UTC.

## Layout

```
energy-load-forecast/
├── src/
│   ├── data.py        # 5 regions, leakage-free features, chronological split
│   └── train.py       # baselines + Ridge + XGBoost per region
├── app/
│   └── streamlit_app.py   # demo: pick a grid and a day, compare vs actual
├── data/              # datasets (auto-downloaded)
├── models/            # trained per-region models (generated)
├── reports/           # metrics.json, per-region charts and predictions
└── requirements.txt
```

## Quick start

```bash
python -m venv .venv
.\.venv\Scripts\activate          # Windows
pip install -r requirements.txt

python -m src.train                  # all 5 grids (~5 min on CPU)
python -m src.train --region DE      # or a single one
streamlit run app/streamlit_app.py
```

## Stack

Python · XGBoost · scikit-learn · Pandas · Matplotlib · Streamlit

## Possible improvements

* **Weather features** (temperature, forecasts) — the main accuracy
  reserve.
* Holiday calendars per country (holiday load resembles weekends).
* Quantile regression — uncertainty intervals instead of point forecasts.
* Monthly walk-forward retraining, as in production.

## License

Code — MIT. PJM data comes from the
[Hourly Energy Consumption](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption)
dataset ([robikscube](https://www.kaggle.com/robikscube), original source
PJM Interconnection). European data — [Open Power System Data](https://open-power-system-data.org/)
(original source ENTSO-E Transparency Platform). All data is distributed
under the terms of the respective sources.
