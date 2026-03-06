"""
Example: Using the Candlestick API client in another project.
"""

from candlestick_client import CandlestickAPI

# ── Connect to your deployed API ─────────────────────────────────────────────
# Replace with your actual AWS endpoint
API_URL = "https://your-app-runner-url.ap-south-1.awsapprunner.com"
# For local testing:
# API_URL = "http://localhost:8000"

api = CandlestickAPI(API_URL)

# ── 1. Health check ──────────────────────────────────────────────────────────
print("Health:", api.health())
print("Classes:", api.list_classes())

# ── 2. Predict from an image file ────────────────────────────────────────────
result = api.predict_image("path/to/candlestick_chart.png")
print(f"\nImage prediction: {result.pattern} ({result.confidence:.1%})")
print(f"Top 3: {result.top_n(3)}")

# ── 3. Predict from OHLC data ────────────────────────────────────────────────
# This is the most useful endpoint — send raw candle data and the API
# renders the chart + classifies it in one step.

import yfinance as yf

# Download recent data for any stock
df = yf.download("RELIANCE.NS", period="2mo", interval="1d")
df = df.reset_index()
df = df.rename(columns={"index": "Date"})

# Use the last 20 candles
recent = df.tail(20)
candles = []
for _, row in recent.iterrows():
    candles.append({
        "Date": str(row["Date"].date()),
        "Open": float(row["Open"]),
        "High": float(row["High"]),
        "Low": float(row["Low"]),
        "Close": float(row["Close"]),
        "Volume": float(row["Volume"]),
    })

result = api.predict_ohlc(candles)
print(f"\nOHLC prediction: {result.pattern} ({result.confidence:.1%})")
print(f"Inference time: {result.inference_time_ms:.1f}ms")

if result.is_pattern:
    print(f"Pattern detected: {result.pattern}")
else:
    print("No significant pattern detected")

# ── 4. Predict from a DataFrame directly ─────────────────────────────────────
result = api.predict_dataframe(recent)
print(f"\nDataFrame prediction: {result.pattern} ({result.confidence:.1%})")

# ── 5. Integrate into a trading bot ──────────────────────────────────────────
"""
# In your trading bot's main loop:

while True:
    candles = fetch_latest_candles(symbol, count=20)
    result = api.predict_ohlc(candles)

    if result.is_pattern and result.confidence > 0.80:
        if result.pattern in ["hammer", "morning_star", "piercing", "engulfing"]:
            place_buy_order(symbol)
        elif result.pattern in ["shooting_star", "evening_star", "dark_cloud_cover", "hanging_man"]:
            place_sell_order(symbol)

    time.sleep(300)  # Check every 5 minutes
"""
