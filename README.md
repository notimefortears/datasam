<div align="center">

# DataSam — Smart Analytics Engine

**A zero-config, plug-and-play analytics platform that turns any CSV into actionable business intelligence.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E?style=flat-square)](LICENSE)

</div>

---

## What is DataSam?

DataSam is an end-to-end analytics engine built for real-world business data. Drop in **any CSV, Excel, or JSON file** — DataSam automatically profiles the schema, selects the right algorithms, and produces:

- **Ensemble anomaly detection** — three independent statistical methods that only fire when they agree
- **Auto-selecting time-series forecasts** — trains multiple models and picks the best one for your data
- **Monthly cohort retention analysis** — track user / customer retention with a visual heatmap and LTV curve
- **Automated insights report** — a downloadable, business-language narrative of every finding, no API key required

All of this lives in a clean, interactive **Streamlit dashboard** ready to demo in any interview or client presentation.

---

## Features

| Capability | Details |
|---|---|
| **Auto Schema Detection** | Identifies date, metric, dimension, and ID columns without any configuration |
| **Anomaly Ensemble** | Isolation Forest + Z-score (3σ) + IQR (1.5×) — flags a point only when ≥ 2 methods agree |
| **Adaptive Forecasting** | Fits Holt-Winters (ETS) and ARIMA; picks the winner by holdout MAPE automatically |
| **Cohort Analysis** | Monthly cohort retention matrix, heatmap visualisation, and cumulative LTV curve |
| **Business Insight Engine** | Synthesises all analyses into a structured, Markdown-exportable business report |
| **Multi-format Ingestion** | CSV, Excel (`.xlsx` / `.xls`), JSON — upload in the UI or point to a local path |
| **Interactive Dashboard** | Five-tab Streamlit app with Plotly charts, KPI cards, and one-click report download |

---

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/notimefortears/datasam.git
cd datasam
pip install -r requirements.txt
```

### 2. Generate sample datasets

```bash
python examples/generate_sample_data.py
```

This creates three realistic synthetic datasets in `examples/`:

| File | Rows | Description |
|---|---|---|
| `ecommerce.csv` | 5,000 | Orders with user IDs, dates, amounts, categories — includes injected anomalies |
| `finance.csv` | 2,190 | Daily OHLCV for three synthetic tickers with volatility spikes |
| `saas.csv` | ~2,300 | Monthly SaaS activity log with user-level retention curve |

### 3. Launch the dashboard

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## How to Use

1. **Select a data source** in the left sidebar — upload your own CSV or choose a sample dataset
2. Navigate to the **Overview** tab to see the auto-detected schema and key metrics at a glance
3. Go to **Anomaly Detection**, choose your feature columns, and click *Run* — flagged records are highlighted in red with hover scores
4. Go to **Forecasting**, pick a date and metric column, set the aggregation frequency, and click *Generate Forecast* — the best model is selected automatically
5. Go to **Cohort Analysis**, select the user ID and date columns, and optionally add a value column for LTV
6. Finally, open the **Insights Report** tab and click *Generate Report* — download the full Markdown narrative

---

## Project Structure

```
datasam/
├── app.py                          # Streamlit entry point
├── requirements.txt
├── config/
│   └── settings.py                 # Global tunable parameters
├── src/
│   ├── core/
│   │   ├── data_loader.py          # Multi-format file ingestion
│   │   └── data_profiler.py        # Auto schema detection engine
│   ├── analytics/
│   │   ├── anomaly_detector.py     # Ensemble anomaly detection
│   │   ├── forecaster.py           # Holt-Winters + ARIMA with auto-selection
│   │   ├── cohort_analyzer.py      # Monthly cohort retention + LTV
│   │   └── insight_generator.py    # Rule-based report engine
│   └── visualizations/
│       └── charts.py               # Plotly chart factory
└── examples/
    └── generate_sample_data.py     # Synthetic dataset generator
```

---

## Analytics Modules

### Anomaly Detector — `src/analytics/anomaly_detector.py`

Three independent methods run in parallel on the same data. A point is flagged as anomalous only when **≥ 2 of 3** methods agree, balancing sensitivity with specificity.

```
Isolation Forest  ──┐
Z-score (3σ)      ──┤── Ensemble vote ──► is_anomaly  (bool)
IQR (1.5×)        ──┘                    anomaly_score (0–1)
```

### Time-Series Forecaster — `src/analytics/forecaster.py`

Both models are trained on an 80 % split and evaluated on a 20 % holdout. The winner (lower MAPE) is re-trained on the full series and used for the final forecast with 95 % confidence intervals.

```
Holt-Winters (ETS) ──┐
                      ├── Compare holdout MAPE ──► Best model ──► Forecast + CI
ARIMA (auto order)  ──┘
```

### Cohort Analyzer — `src/analytics/cohort_analyzer.py`

Groups every user by their **first activity month** (cohort). For each subsequent month, it measures what fraction of that cohort returned — producing a retention matrix and optionally a cumulative average LTV curve.

### Insight Generator — `src/analytics/insight_generator.py`

Produces a structured, business-language Markdown report covering:

- **Executive summary** — data shape, completeness, metric statistics
- **Anomaly findings** — count, rate, highest-scoring event
- **Forecasting outlook** — trend direction, projected end-period value, model confidence
- **Cohort summary** — Month-1 and Month-3 retention, churn decay narrative
- **Strategic recommendations** — prioritised, actionable next steps

---

## Tech Stack

| Layer | Library |
|---|---|
| Dashboard | Streamlit |
| Data processing | pandas, NumPy |
| Statistical anomaly detection | scikit-learn (Isolation Forest) |
| Statistical anomaly detection | SciPy (Z-score) |
| Time-series modelling | statsmodels (ExponentialSmoothing, SARIMAX) |
| Visualisation | Plotly |
| File I/O | openpyxl (Excel support) |

---

## Configuration

All tuneable parameters live in `config/settings.py` and are also exposed as **sidebar sliders** in the dashboard.

| Parameter | Default | Description |
|---|---|---|
| `anomaly_contamination` | `0.05` | Expected fraction of anomalies (Isolation Forest) |
| `z_score_threshold` | `3.0` | Standard deviations for Z-score outlier flag |
| `iqr_multiplier` | `1.5` | Fence multiplier for IQR outlier flag |
| `forecast_periods` | `30` | Number of future periods to project |
| `min_cohort_size` | `5` | Minimum users per cohort (smaller cohorts are dropped) |

---

## License

MIT — see [LICENSE](LICENSE) for details.

---

<div align="center">

Built as a portfolio project · Contributions welcome · 
[Open an issue](https://github.com/notimefortears/datasam/issues) · 
[Connect on LinkedIn](https://linkedin.com/in/notimefortears)

</div>
