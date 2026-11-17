from datetime import datetime, timedelta
from fastapi import FastAPI
import httpx
from pydantic import BaseModel
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

app = FastAPI()

tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
model.eval()

LABELS = ["positive", "negative", "neutral"]


def predict(texts: list[str]) -> list[dict]:
    inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
    with torch.inference_mode():
        probs = torch.softmax(model(**inputs).logits, dim=-1)
    max_probs, preds = probs.max(dim=-1)
    return [
        {"headline": t, "sentiment": LABELS[i.item()], "confidence": round(s.item(), 4)}
        for t, i, s in zip(texts, preds, max_probs)
    ]


class TextRequest(BaseModel):
    text: str


@app.post("/predict")
def predict_endpoint(req: TextRequest):
    return predict([req.text])[0]


@app.get("/sentiment/{ticker}")
async def ticker_sentiment(ticker: str):
    to_date = datetime.now().strftime("%Y-%m-%d")
    from_date = (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d")
    url = f"https://finnhub.io/api/v1/company-news?symbol={ticker.upper()}&from={from_date}&to={to_date}&token=dbtr7mhr01qtr41g6uvgdbtr7mhr01qtr41g6v00"

    async with httpx.AsyncClient(timeout=10.0) as client:
        res = (await client.get(url)).json()

    news_items = [
        item
        for item in res
        if isinstance(res, list) and item.get("headline", "").strip()
    ][:5]
    headlines = [item["headline"].strip() for item in news_items]
    scored = predict(headlines) if headlines else []

    articles = [
        {
            **s,
            "url": item.get("url", ""),
            "date": (
                datetime.fromtimestamp(item["datetime"]).strftime("%b %d, %Y")
                if item.get("datetime")
                else ""
            ),
        }
        for s, item in zip(scored, news_items)
    ]
    return {"ticker": ticker.upper(), "articles": articles}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
