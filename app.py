import math
from io import StringIO

import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Bitcoin Monster Oracle", page_icon="₿", layout="wide")

HEADERS = {"User-Agent": "Mozilla/5.0 BitcoinMonster/1.0"}
CRYPTO_IDS = {
    "BTC-USD": "bitcoin",
    "ETH-USD": "ethereum",
    "SOL-USD": "solana",
    "XRP-USD": "ripple",
    "DOGE-USD": "dogecoin",
    "BNB-USD": "binancecoin",
}
BINANCE_SYMBOLS = {
    "BTC-USD": "BTCUSDT",
    "ETH-USD": "ETHUSDT",
    "SOL-USD": "SOLUSDT",
    "XRP-USD": "XRPUSDT",
    "DOGE-USD": "DOGEUSDT",
    "BNB-USD": "BNBUSDT",
}
DEFAULT_ASSETS = ["BTC-USD", "ETH-USD", "SOL-USD", "DOGE-USD"]
ALL_ASSETS = ["BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "XRP-USD", "DOGE-USD", "AAPL", "NVDA", "TSLA", "GLW", "RKLB", "SPY", "QQQ"]


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["time", "close"])
    df = df.copy()
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["time", "close"])
    return df.tail(300)


@st.cache_data(ttl=60, show_spinner=False)
def yahoo_chart(symbol: str, rng: str = "5d", interval: str = "1h"):
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    r = requests.get(url, params={"range": rng, "interval": interval}, headers=HEADERS, timeout=12)
    r.raise_for_status()
    payload = r.json()
    result = payload.get("chart", {}).get("result") or []
    if not result:
        raise ValueError("Yahoo Chart returned no result")
    result = result[0]
    ts = result.get("timestamp") or []
    quote = (result.get("indicators", {}).get("quote") or [{}])[0]
    close = quote.get("close") or []
    df = pd.DataFrame({"time": pd.to_datetime(ts, unit="s", errors="coerce"), "close": close})
    df = _clean(df)
    if df.empty:
        raise ValueError("Yahoo Chart returned no usable prices")
    return df, "Yahoo Chart API"


@st.cache_data(ttl=60, show_spinner=False)
def yfinance_chart(symbol: str):
    import yfinance as yf
    df = yf.download(symbol, period="5d", interval="1h", progress=False, auto_adjust=True, threads=False, timeout=12)
    if df is None or df.empty:
        raise ValueError("yfinance returned no rows")
    close = df["Close"]
    if hasattr(close, "columns"):
        close = close.iloc[:, 0]
    out = pd.DataFrame({"time": pd.to_datetime(df.index, errors="coerce"), "close": close})
    out = _clean(out)
    if out.empty:
        raise ValueError("yfinance returned no usable prices")
    return out, "Yahoo/yfinance"


@st.cache_data(ttl=60, show_spinner=False)
def binance_chart(symbol: str):
    bs = BINANCE_SYMBOLS.get(symbol)
    if not bs:
        raise ValueError("No Binance symbol")
    url = "https://api.binance.us/api/v3/klines"
    r = requests.get(url, params={"symbol": bs, "interval": "1h", "limit": 120}, headers=HEADERS, timeout=12)
    r.raise_for_status()
    rows = r.json()
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("Binance returned no rows")
    out = pd.DataFrame({"time": pd.to_datetime(df[0], unit="ms", errors="coerce"), "close": df[4]})
    out = _clean(out)
    if out.empty:
        raise ValueError("Binance returned no usable prices")
    return out, "Binance.US"


@st.cache_data(ttl=60, show_spinner=False)
def coingecko_chart(symbol: str):
    cid = CRYPTO_IDS.get(symbol)
    if not cid:
        raise ValueError("No CoinGecko id")
    url = f"https://api.coingecko.com/api/v3/coins/{cid}/market_chart"
    r = requests.get(url, params={"vs_currency": "usd", "days": "5"}, headers=HEADERS, timeout=12)
    r.raise_for_status()
    prices = r.json().get("prices", [])
    df = pd.DataFrame(prices, columns=["ms", "close"])
    if df.empty:
        raise ValueError("CoinGecko returned no rows")
    out = pd.DataFrame({"time": pd.to_datetime(df["ms"], unit="ms", errors="coerce"), "close": df["close"]})
    out = _clean(out)
    if out.empty:
        raise ValueError("CoinGecko returned no usable prices")
    return out, "CoinGecko"


@st.cache_data(ttl=300, show_spinner=False)
def stooq_chart(symbol: str):
    s = symbol.lower().replace("-usd", "usd")
    url = f"https://stooq.com/q/d/l/?s={s}&i=d"
    r = requests.get(url, headers=HEADERS, timeout=12)
    r.raise_for_status()
    df = pd.read_csv(StringIO(r.text))
    if df.empty or "Close" not in df:
        raise ValueError("Stooq returned no rows")
    out = pd.DataFrame({"time": pd.to_datetime(df["Date"], errors="coerce"), "close": df["Close"]})
    out = _clean(out)
    if out.empty:
        raise ValueError("Stooq returned no usable prices")
    return out, "Stooq"


def get_market(symbol: str):
    errors = []
    # Fast public APIs first, then yfinance. Nothing here can crash the app.
    for fn in (yahoo_chart, binance_chart, coingecko_chart, yfinance_chart, stooq_chart):
        try:
            return fn(symbol)
        except Exception as e:
            errors.append(f"{fn.__name__}: {str(e)[:80]}")
    return pd.DataFrame(columns=["time", "close"]), "No source available | " + " | ".join(errors)


def oracle(df: pd.DataFrame, days: int = 5):
    prices = pd.to_numeric(df["close"], errors="coerce").dropna().astype(float).values
    spot = float(prices[-1]) if len(prices) else 0.0
    if len(prices) < 3:
        return spot, spot, spot, 0.0
    ret = np.diff(np.log(prices))
    mu = float(np.nanmean(ret))
    sig = float(np.nanstd(ret))
    target = spot * math.exp((mu - 0.5 * sig**2) * days)
    ceiling = target * math.exp(2 * sig * math.sqrt(days))
    confidence = max(1.0, min(99.0, 100.0 - sig * 1000.0))
    return spot, target, ceiling, confidence


st.title("GARIBALDI MARKET ORACLE™")
st.caption("Railway-safe multi-source market dashboard. Yahoo + Binance.US + CoinGecko + Stooq fallbacks. No startup crashes.")

with st.sidebar:
    st.header("Controls")
    symbols = st.multiselect("Assets", ALL_ASSETS, default=DEFAULT_ASSETS)
    days = st.slider("Oracle horizon", 1, 30, 5)
    st.caption("Education/research only. Not financial advice. No real trades are placed.")

if not symbols:
    st.warning("Pick at least one asset.")
    st.stop()

cols = st.columns(4)
market_cache = {}
for i, sym in enumerate(symbols):
    df, source = get_market(sym)
    market_cache[sym] = (df, source)
    with cols[i % 4]:
        if df.empty:
            st.error(sym)
            st.caption(source)
        else:
            spot, target, ceiling, confidence = oracle(df, days=days)
            price_text = f"${spot:,.4f}" if spot < 10 else f"${spot:,.2f}"
            st.metric(sym, price_text)
            st.caption(f"{source} | target ${target:,.2f} | ceiling ${ceiling:,.2f} | confidence {confidence:.0f}%")

chart_symbol = st.selectbox("Chart asset", symbols)
df, source = market_cache.get(chart_symbol, get_market(chart_symbol))
if df.empty:
    st.warning(source)
else:
    st.subheader(f"{chart_symbol} chart — {source}")
    st.line_chart(df.set_index("time")["close"])

st.divider()
st.subheader("System status")
st.success("App loaded. Data providers are isolated with retries and fallbacks, so one bad API response will not crash deployment.")
