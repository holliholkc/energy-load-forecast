# ⚡ Energy Load Forecast

> Day-ahead hourly load forecasting for the PJM East power grid.
> XGBoost vs naive baselines — and here, unlike with stocks, ML wins.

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

Test: **2017-01 — 2018-08** (13,895 hours, strictly after the 2002–2016
training period).

| Model | MAE, MW | RMSE, MW | MAPE | R² |
|---|---|---|---|---|
| Persistence-24h ("tomorrow = today") | 2300 | 3134 | 7.32% | 0.738 |
| Persistence-168h ("same as last week") | 3513 | 4796 | 11.00% | 0.387 |
| Ridge | 1987 | 2639 | 6.32% | 0.814 |
| **XGBoost** | **1887** | **2554** | **5.99%** | **0.826** |

**XGBoost cuts MAE by 18% relative to the naive forecast.**

![Sample weeks](reports/sample_weeks.png)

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

* In summer the load profile is smooth (air conditioning) and the model
  fits almost perfectly; winter load is more chaotic and contributes most
  of the error.
* The main untapped reserve is **weather data**: temperature is the
  dominant load driver. Industrial day-ahead systems with weather
  features reach 2–3% MAPE vs our 6%.

![MAE by hour](reports/mae_by_hour.png)
![Feature importance](reports/feature_importance.png)

## Data

[Hourly Energy Consumption](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption)
(Kaggle) — hourly consumption from PJM Interconnection. The PJME region
(US East) is used: 145k hours, 2002–2018. The file is downloaded
automatically on the first `src.train` run (via kagglehub), or manually
from the dataset page into `data/PJME_hourly.csv`.

## Layout

```
energy-load-forecast/
├── src/
│   ├── data.py        # loading, leakage-free features, chronological split
│   └── train.py       # baselines + Ridge + XGBoost, metrics, charts
├── app/
│   └── streamlit_app.py   # demo: pick a day, compare forecast vs actual
├── data/              # PJME_hourly.csv (auto-downloaded)
├── models/            # trained models (generated)
├── reports/           # metrics.json, charts, test predictions
└── requirements.txt
```

## Quick start

```bash
python -m venv .venv
.\.venv\Scripts\activate          # Windows
pip install -r requirements.txt

python -m src.train               # ~2 minutes on CPU
streamlit run app/streamlit_app.py
```

## Stack

Python · XGBoost · scikit-learn · Pandas · Matplotlib · Streamlit

## Possible improvements

* **Weather features** (temperature, forecasts) — the main accuracy
  reserve.
* Holiday calendar (holiday load resembles weekends).
* Quantile regression — uncertainty intervals instead of point forecasts.
* Monthly walk-forward retraining, as in production.

## License

Code — MIT. The
[Hourly Energy Consumption](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption)
dataset belongs to its author ([robikscube](https://www.kaggle.com/robikscube));
the underlying data comes from PJM Interconnection and is distributed
under the terms shown on the dataset page.
