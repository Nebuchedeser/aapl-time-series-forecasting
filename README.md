# Apple Stock Price Forecasting

A Python time-series analysis of Apple (AAPL) daily prices in 2023 and 2024. The project compares January-only forecasting baselines, explores trend and seasonality retrospectively, and tests a peer-stock adjustment on a 12-point monthly series.

ITC 6002 Exploring and Analyzing Data group project, Deree – The American College of Greece, December 2025.

The project team was Nikitas Valtadoros, David Frederick, and Dimitrios Bechrakis.

## What we found

| Method | Evaluation | 2023 MAPE | 2024 MAPE |
| --- | --- | ---: | ---: |
| Naive | January fit, February–December test | **17.62%** | 13.58% |
| Moving average | January fit, February–December test | 17.98% | **13.25%** |
| Simple exponential smoothing | January fit, February–December test | 17.67% | 13.50% |
| Linear trend | Full-year fit, scored on February–December | 4.10% | 4.58% |
| Linear trend with 21-trading-day seasonality | Full-year fit, scored on February–December | 4.08% | 4.50% |

MAPE is mean absolute percentage error. The naive method had the lowest January-only test error in 2023, and the moving average led in 2024. The trend and seasonal models had access to the months they were scored on, so their smaller errors describe retrospective fit.

![2024 January-only forecasts for the naive, moving-average, and simple exponential smoothing methods](results/Part_C_2024/plot_level_subplots.png)

The monthly reference-class adjustment increased MAPE from **4.76% to 17.88%** in the archived run. The script estimates an adjustment from ten peer tickers and falls back to simulated ratios if peer data are unavailable. [Monthly adjustment plot](results/Part_E_Adjustment/adjustment_plot.png)

## Run locally

From the repository root, install the dependencies in a Python 3.12 virtual environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Save an AAPL daily CSV with columns `Date`, `Close`, `High`, `Low`, `Open`, and `Volume` to `data/raw/AAPL_daily_2023_2024_raw.csv`. The course snapshot used adjusted Yahoo Finance prices, covered January 3, 2023 through December 30, 2024, and had 501 rows. Fresh downloads may reflect later price adjustments. [Yahoo Finance historical data](https://finance.yahoo.com/quote/AAPL/history/)

To fetch the input locally and enable the peer-data experiment, install `yfinance` and run the following from the repository root. [yfinance download reference](https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html)

```bash
python -m pip install yfinance
python - <<'PY'
from pathlib import Path

import yfinance as yf

prices = yf.download(
    "AAPL",
    start="2023-01-01",
    end="2024-12-31",
    auto_adjust=True,
    multi_level_index=False,
)
if prices is None or prices.empty:
    raise SystemExit("No AAPL prices were returned. Supply a local CSV and rerun.")

path = Path("data/raw/AAPL_daily_2023_2024_raw.csv")
path.parent.mkdir(parents=True, exist_ok=True)
prices.to_csv(path, index_label="Date")
PY
```

```bash
python preprocessing.py
python check_outliers.py
python main.py
```

Preprocessing builds the yearly datasets and a 2024 sample with one observation per month. The outlier check reports unusual price levels and daily returns. The analysis regenerates the tables and plots in `results/`, replacing the archived copies in your checkout. The simulated peer adjustment varies between runs.

## Archived results

- [2023 model metrics](results/Part_B_2023/metrics_2023.csv)
- [2024 model metrics](results/Part_C_2024/metrics_2024.csv)
- [Year-over-year comparison](results/Part_D_Comparison/comparison_table.csv)
- [Monthly adjustment metrics](results/Part_E_Adjustment/part_e_metrics.csv)
