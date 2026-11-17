# Assignment 05: FinBERT Financial News Sentiment (FastAPI + Streamlit)

For this assignment, I built a simple financial news sentiment analysis web app for big tech stocks (NVDA, MSFT, and AAPL). 

Here's how the pieces connect:
- [FinBERT](https://huggingface.co/ProsusAI/finbert): A specialized BERT model pre-trained on financial text for sentiment analysis. I use it to classify financial headlines into positive, negative, or neutral along with confidence scores.
- [Finnhub API](https://finnhub.io/): Fetches the top 5 recent market news articles for the selected stock ticker directly from the web, along with their publication dates and article links.
- FastAPI ([api.py](api.py)): Backend API that fetches the Finnhub news and runs FinBERT inference in the background.
- Streamlit ([app.py](app.py)): Frontend UI to view scored stock news or test custom financial sentences.

![Streamlit UI](streamlit_ui.png)

> [!NOTE]  
> The Finnhub API key in [api.py](api.py) was left intentionally in the code because it is a free public tier key I obtained for this demo, so anyone running this assignment can test live news fetching right out of the box without signing up for an account.

---

## How to run

> [!IMPORTANT]  
> I use [uv](https://docs.astral.sh/uv/getting-started/installation/) instead of pip.

> [!TIP]  
> `uv sync` installs the lightweight CPU-only version of PyTorch instead of regular PyTorch. Since headline inference is lightweight and doesn't need a GPU, this avoids downloading ~2.5 GB of unnecessary NVIDIA/CUDA packages.

```bash
git clone https://github.com/aayamrajshakya/ie7374-mlops.git
cd ie7374-mlops/Assignment05
uv sync # install dependencies
uv run python api.py    # start fastapi backend
uv run streamlit run app.py # start streamlit ui in another terminal
```
