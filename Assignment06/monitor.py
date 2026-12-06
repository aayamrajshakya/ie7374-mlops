"""Financial news sentiment scoring and drift monitoring using Hugging Face transformers and Evidently AI."""

import argparse
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
import warnings

warnings.filterwarnings("ignore", category=SyntaxWarning, module=r"evidently.*")
warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"scipy.*")

import httpx
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset, DataSummaryPreset

FINNHUB_TOKEN = "dbtr7mhr01qtr41g6uvgdbtr7mhr01qtr41g6v00"
MODEL_NAME = "9mark9/finbert-deberta-large-sentiment"

BASE_DIR = Path(__file__).resolve().parent
REFERENCE_PATH = BASE_DIR / "data" / "reference_news.csv"
DEFAULT_REPORT_PATH = BASE_DIR / "reports" / "drift_report.html"

SCHEMA = DataDefinition(
    numerical_columns=["headline_length", "word_count", "confidence"],
    categorical_columns=["ticker", "sentiment"],
)

SIMULATED_DRIFT_HEADLINES = [
    ("NVDA", "Export ban slashes NVIDIA revenue outlook by 40%"),
    ("NVDA", "NVIDIA shares plunge on severe data center order cancellations and probe"),
    ("NVDA", "Analysts downgrade NVIDIA amid unexpected inventory glut and margin collapse"),
    ("NVDA", "Emergency chip recall hits NVIDIA server shipments worldwide"),
    ("MSFT", "Microsoft Azure outage disrupts global banking operations for third straight day"),
    ("MSFT", "Antitrust regulators seek steep breakup penalties against Microsoft Cloud"),
    ("MSFT", "Microsoft cuts annual guidance sharply after weak enterprise software spending"),
    ("AAPL", "Apple slashes iPhone production forecast 30% on collapsing global demand"),
    ("AAPL", "Major supply chain halt stalls Apple flagship device assembly in Asia"),
    ("AAPL", "Apple warns investors of steep quarterly revenue shortfall and rising tariffs"),
    ("TSLA", "Tesla recalls 800,000 vehicles over critical battery safety defect"),
    ("TSLA", "Tesla margins tumble as price war accelerates across global EV markets"),
]


@lru_cache(maxsize=1)
def load_model():
    """Load and cache the tokenizer and sequence classification model."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    model.eval()
    return tokenizer, model


def predict_sentiment(texts: list[str]) -> list[tuple[str, float]]:
    """Run sentiment inference on a list of headlines and return (label, confidence)."""
    if not texts:
        return []
    tokenizer, model = load_model()
    inputs = tokenizer(
        texts, padding=True, truncation=True, max_length=96, return_tensors="pt"
    )
    with torch.inference_mode():
        probs = torch.softmax(model(**inputs).logits, dim=-1)
    max_probs, preds = probs.max(dim=-1)
    return [
        (model.config.id2label[i.item()].lower(), round(s.item(), 4))
        for i, s in zip(preds, max_probs)
    ]


def build_scored_dataframe(rows: list[tuple[str, str]]) -> pd.DataFrame:
    """Score (ticker, headline) pairs with the sentiment model and compute monitoring features."""
    if not rows:
        return pd.DataFrame(
            columns=["ticker", "headline", "headline_length", "word_count", "sentiment", "confidence"]
        )
    tickers = [t for t, _ in rows]
    headlines = [h.strip() for _, h in rows]
    preds = predict_sentiment(headlines)
    return pd.DataFrame(
        {
            "ticker": tickers,
            "headline": headlines,
            "headline_length": [len(h) for h in headlines],
            "word_count": [len(h.split()) for h in headlines],
            "sentiment": [label for label, _ in preds],
            "confidence": [conf for _, conf in preds],
        }
    )


def fetch_live_news(tickers: list[str], limit_per_ticker: int = 8) -> pd.DataFrame:
    """Fetch recent headlines from Finnhub for the given tickers and score them."""
    to_date = datetime.now().strftime("%Y-%m-%d")
    from_date = (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d")
    rows: list[tuple[str, str]] = []

    with httpx.Client(timeout=10.0) as client:
        for ticker in tickers:
            url = (
                f"https://finnhub.io/api/v1/company-news"
                f"?symbol={ticker.upper()}&from={from_date}&to={to_date}&token={FINNHUB_TOKEN}"
            )
            try:
                resp = client.get(url)
                resp.raise_for_status()
                res = resp.json()
            except (httpx.HTTPError, ValueError):
                continue
            if not isinstance(res, list):
                continue
            headlines = [
                item["headline"].strip()
                for item in res
                if isinstance(item, dict) and item.get("headline", "").strip()
            ][:limit_per_ticker]
            rows.extend((ticker.upper(), h) for h in headlines)

    return build_scored_dataframe(rows)


def load_reference_data(path: Path = REFERENCE_PATH) -> pd.DataFrame:
    """Load the baseline reference dataset."""
    return pd.read_csv(path)


def run_drift_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    output_path: Path = DEFAULT_REPORT_PATH,
) -> Path:
    """Run Evidently DataSummary + DataDrift presets and save an HTML report."""
    cols = ["ticker", "headline_length", "word_count", "sentiment", "confidence"]
    ref_ds = Dataset.from_pandas(reference_df[cols], data_definition=SCHEMA)
    cur_ds = Dataset.from_pandas(current_df[cols], data_definition=SCHEMA)

    report = Report([DataSummaryPreset(), DataDriftPreset()])
    snapshot = report.run(cur_ds, ref_ds)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(output_path))
    return output_path


def main():
    """CLI entrypoint for running sentiment + Evidently drift checks."""
    parser = argparse.ArgumentParser(description="Financial Sentiment + Evidently AI Drift Monitor")
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=["NVDA", "MSFT", "AAPL"],
        help="Stock tickers to fetch live news for.",
    )
    parser.add_argument(
        "--simulate-drift",
        action="store_true",
        help="Use synthetic bearish/crisis headlines to demonstrate drift detection.",
    )
    args = parser.parse_args()

    reference_df = load_reference_data()
    if args.simulate_drift:
        print("Scoring simulated bearish drift headlines...")
        current_df = build_scored_dataframe(SIMULATED_DRIFT_HEADLINES)
    else:
        print(f"Fetching & scoring live Finnhub news for {', '.join(args.tickers)}...")
        current_df = fetch_live_news(args.tickers)

    if current_df.empty:
        raise SystemExit("No headlines returned to evaluate.")

    report_path = run_drift_report(reference_df, current_df)
    print(f"\nReference rows: {len(reference_df)} | Current rows: {len(current_df)}")
    print("Current sentiment counts:", current_df["sentiment"].value_counts().to_dict())
    print(f"Evidently drift report saved to: {report_path}")


if __name__ == "__main__":
    main()
