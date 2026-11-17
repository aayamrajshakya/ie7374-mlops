import requests
import streamlit as st

API = "http://127.0.0.1:8000"

ICONS = {"positive": "🟢", "neutral": "⚪", "negative": "🔴"}

# sidebar legend
st.sidebar.title("Sentiment Legend")
st.sidebar.markdown("🟢 **Positive**")
st.sidebar.markdown("⚪ **Neutral**")
st.sidebar.markdown("🔴 **Negative**")

st.title("FinBERT Sentiment Analyzer")

# stock news
ticker = st.selectbox("Stock:", ["NVDA", "MSFT", "AAPL"])
if st.button("Analyze News"):
    st.session_state["news"] = (
        requests.get(f"{API}/sentiment/{ticker}").json().get("articles", [])
    )

if "news" in st.session_state:
    for a in st.session_state["news"]:
        icon = ICONS.get(a["sentiment"].lower(), "⚪")
        link = f" [↗]({a['url']})" if a.get("url") else ""
        date_str = f" *({a['date']})*" if a.get("date") else ""
        st.write(f"{icon} ({a['confidence']:.0%}){date_str} {a['headline']}{link}")

st.divider()

# custom sentence sentiment prediction
text = st.text_input(
    "Sentence:", "NVIDIA reports record quarterly revenue beating expectations."
)
if st.button("Predict"):
    res = requests.post(f"{API}/predict", json={"text": text}).json()
    st.session_state["pred"] = res

if "pred" in st.session_state:
    p = st.session_state["pred"]
    icon = ICONS.get(p["sentiment"].lower(), "⚪")
    st.write(f"{icon} **{p['sentiment'].upper()}** ({p['confidence']:.0%})")
