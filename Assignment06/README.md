# Assignment 06: Sentiment & Data Drift Monitoring (Evidently AI + Streamlit)

A minimal data and prediction drift monitor for financial news sentiment, built with Evidently AI and Streamlit on top of the sentiment pipeline from Assignment 05.

It compares a 24-article baseline dataset (`data/reference_news.csv`) against live headlines fetched from [Finnhub](https://finnhub.io/) and scored with [`9mark9/finbert-deberta-large-sentiment`](https://huggingface.co/9mark9/finbert-deberta-large-sentiment). Evidently AI checks for shifts in text length, word count, ticker mix, predicted sentiment, and confidence, then renders an interactive HTML report inside Streamlit.

![Monitoring Pipeline](assets/monitoring_pipeline.jpg)

*Diagram source: [MLOps: Monitoring ML Models with Evidently (Medium article that I referenced for this lab)](https://medium.com/@mlopsomari/mlops-monitoring-ml-models-with-evidently-ae9d14e60dab)*

## Structure

```text
Assignment06/
├── assets/                     # diagram and screenshots used in readme
├── data/
│   └── reference_news.csv      # 24 baseline headlines with sentiment & stats
├── .gitignore                  
├── README.md                  
├── app.py                      # streamlit dashboard and embedded evidently report
├── monitor.py                  # finnhub fetcher, sentiment inference, and drift report
├── pyproject.toml              # project dependencies (uv)
├── reports/
│   └── drift_report.html       # generated interactive evidently HTML report
└── uv.lock                     # locked dependency versions
```

---

## How to run

> [!NOTE]  
> I use [uv](https://docs.astral.sh/uv/getting-started/installation/). I use CPU-only PyTorch because inferencing doesn't require a GPU.

```bash
git clone https://github.com/aayamrajshakya/ie7374-mlops.git
cd ie7374-mlops/Assignment06
uv sync
uv run streamlit run app.py
```
Open [http://localhost:8501](http://localhost:8501) and click `Run Drift Check`. Toggle `Use sample bearish headlines` in the sidebar to test drift detection against negative news.

CLI:
```bash
uv run python monitor.py --tickers NVDA MSFT AAPL
uv run python monitor.py --simulate-drift
```
Outputs the report to [`reports/drift_report.html`](reports/drift_report.html) (a sample report is already included in the repo).

---

## Visuals

| Live Finnhub News | Sample Bearish Drift |
| :---: | :---: |
| ![Live News](assets/live_news.png) | ![Simulated Drift](assets/bearish_drift.png) |
| *Live Finnhub headlines compared against `reference_news.csv` (21% negative, +0% vs baseline).* | *Sample bearish batch pushing negative sentiment to 100% (+79% vs baseline).* |

### Evidently Drift Detection
![Evidently Drift Details](assets/drift_details.png)

In the report above, Evidently compares the current batch (red) against the `reference_news.csv` baseline (gray):
- **Confidence shift (top):** On the baseline news, model confidence was spread between `0.83` and `0.95` (`mean: 0.90`, `std: 0.03`). On the sample bearish headlines, every prediction clustered at `1.00` (`mean: 1.00`, `std: 0.00`), showing up as a single red spike on the histogram.
- **Dataset Drift (bottom):** Evidently tests all `5` monitored columns (`ticker`, `headline_length`, `word_count`, `sentiment`, and `confidence`) for distribution shifts. Because `5` out of `5` columns drifted (`1.0` share of drifted columns vs. the `0.5` threshold), **Dataset Drift is detected**, meaning both the incoming text characteristics (input/covariate drift) and the model's outputs (prediction drift) have shifted enough from the baseline to warrant investigation or retraining.

### Data Drift Summary Table
![Data Drift Summary](assets/data_drift_summary.png)

*Column-by-column breakdown from [`reports/drift_report.html`](reports/drift_report.html) showing the reference vs. current distributions alongside each statistical test (`K-S p_value` for numerical columns and `chi-square p_value` for categorical columns). Since Drift Score is a p-value, any score below `0.05` flags drift (so `0` means the shift is statistically strongest, not zero drift).*
