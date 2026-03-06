"""
Phase 4 — Live Inference System (Dhan API Integration).

Components:
    1. CandleAggregator  — aggregates WebSocket LTP ticks into OHLC candles
    2. LivePredictor      — maintains a rolling window, renders in-memory,
                            runs model.predict(), and fires alerts/actions
    3. DhanWebSocketClient — connects to Dhan WebSocket feed and drives the loop

The entire pipeline operates in RAM (BytesIO) — no disk I/O in the hot path.
"""

import io
import os
import sys
import json
import time
import datetime as dt
import threading
from collections import deque
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config

import tensorflow as tf
from image_generator import to_normalized_array


# ══════════════════════════════════════════════════════════════════════════════
# 1. Candle Aggregator — ticks → OHLC bars
# ══════════════════════════════════════════════════════════════════════════════

class CandleAggregator:
    """
    Aggregates streaming LTP (Last Traded Price) ticks into fixed-interval
    OHLC candles (e.g. 1-min or 5-min).

    Usage:
        agg = CandleAggregator(interval_seconds=300)  # 5 min
        agg.on_tick(price=1550.25, timestamp=datetime.now())
        completed = agg.get_completed_candles()
    """

    def __init__(self, interval_seconds: int = 300):
        self.interval = interval_seconds
        self._current_bar: Optional[Dict] = None
        self._bar_start: Optional[dt.datetime] = None
        self._completed: List[Dict] = []

    def on_tick(self, price: float, timestamp: dt.datetime) -> Optional[Dict]:
        """
        Feed a new tick.  Returns the completed candle dict if a bar just closed,
        otherwise None.
        """
        if self._current_bar is None:
            self._start_new_bar(price, timestamp)
            return None

        # Check if this tick belongs to a new bar
        elapsed = (timestamp - self._bar_start).total_seconds()
        if elapsed >= self.interval:
            closed = self._close_bar()
            self._start_new_bar(price, timestamp)
            return closed

        # Update current bar
        self._current_bar["High"] = max(self._current_bar["High"], price)
        self._current_bar["Low"] = min(self._current_bar["Low"], price)
        self._current_bar["Close"] = price
        self._current_bar["Volume"] += 1  # tick count as proxy
        return None

    def _start_new_bar(self, price: float, timestamp: dt.datetime) -> None:
        self._bar_start = timestamp
        self._current_bar = {
            "Date": timestamp,
            "Open": price,
            "High": price,
            "Low": price,
            "Close": price,
            "Volume": 1,
        }

    def _close_bar(self) -> Dict:
        bar = self._current_bar.copy()
        self._completed.append(bar)
        return bar

    def get_completed_candles(self) -> List[Dict]:
        """Return all completed candles and clear the buffer."""
        candles = self._completed.copy()
        self._completed.clear()
        return candles


# ══════════════════════════════════════════════════════════════════════════════
# 2. Live Predictor — rolling window + in-memory inference
# ══════════════════════════════════════════════════════════════════════════════

class LivePredictor:
    """
    Maintains a rolling deque of the last `window_size` candles.
    When a new candle arrives:
        1. Append to deque
        2. If deque is full, render chart → BytesIO → NumPy → model.predict()
        3. If confidence ≥ threshold, fire the callback
    """

    def __init__(
        self,
        model_path: str,
        window_size: int = config.LIVE_BUFFER_SIZE,
        threshold: float = config.PREDICTION_THRESHOLD,
        on_signal: Optional[Callable] = None,
    ):
        """
        Parameters
        ----------
        model_path : str
            Path to the saved .keras / .h5 model file.
        window_size : int
            Number of candles in each chart image.
        threshold : float
            Minimum softmax confidence to emit a signal.
        on_signal : callable(label: str, confidence: float, candle: dict)
            Callback fired when a pattern is detected above threshold.
        """
        print(f"[LivePredictor] Loading model from {model_path} …")
        self.model = tf.keras.models.load_model(model_path)
        self.window_size = window_size
        self.threshold = threshold
        self.on_signal = on_signal or self._default_signal_handler
        self._buffer: deque = deque(maxlen=window_size)

    def feed_candle(self, candle: Dict) -> Optional[Tuple[str, float]]:
        """
        Feed one completed OHLC candle dict.
        Returns (label, confidence) if a pattern is detected, else None.
        """
        self._buffer.append(candle)

        if len(self._buffer) < self.window_size:
            remaining = self.window_size - len(self._buffer)
            print(f"[LivePredictor] Buffering… {remaining} more candle(s) needed")
            return None

        # Build DataFrame from buffer
        window_df = pd.DataFrame(list(self._buffer))

        # Render in-memory and normalise
        img_arr = to_normalized_array(window_df)          # (H, W, 3) float32
        img_batch = np.expand_dims(img_arr, axis=0)       # (1, H, W, 3)

        # Predict
        probs = self.model.predict(img_batch, verbose=0)[0]  # (num_classes,)
        top_idx = int(np.argmax(probs))
        top_conf = float(probs[top_idx])
        top_label = config.CLASS_NAMES[top_idx]

        # Skip "no_pattern" and low-confidence
        if top_label == config.NO_PATTERN_LABEL or top_conf < self.threshold:
            return None

        self.on_signal(top_label, top_conf, candle)
        return (top_label, top_conf)

    @staticmethod
    def _default_signal_handler(label: str, confidence: float, candle: Dict) -> None:
        ts = candle.get("Date", "?")
        print(
            f"\n🚨  SIGNAL  │  {label}  │  confidence={confidence:.2%}"
            f"  │  close={candle.get('Close', '?')}  │  time={ts}"
        )


# ══════════════════════════════════════════════════════════════════════════════
# 3. Dhan WebSocket Client
# ══════════════════════════════════════════════════════════════════════════════

class DhanWebSocketClient:
    """
    Connects to the Dhan WebSocket feed, aggregates ticks into candles,
    and drives the LivePredictor.

    Requires:
        pip install dhanhq

    Environment variables (or set in config.py):
        DHAN_CLIENT_ID
        DHAN_ACCESS_TOKEN
    """

    def __init__(
        self,
        model_path: str,
        security_id: str,
        exchange_segment: str = "NSE_EQ",
        candle_interval_sec: int = 300,
        on_signal: Optional[Callable] = None,
    ):
        self.security_id = security_id
        self.exchange_segment = exchange_segment

        self.aggregator = CandleAggregator(interval_seconds=candle_interval_sec)
        self.predictor = LivePredictor(
            model_path=model_path,
            on_signal=on_signal,
        )

        # Lazy import — only needed if actually running live
        try:
            from dhanhq import marketfeed
            self._marketfeed = marketfeed
        except ImportError:
            raise ImportError(
                "dhanhq is not installed. Run:  pip install dhanhq"
            )

        self._client_id = config.DHAN_CLIENT_ID
        self._access_token = config.DHAN_ACCESS_TOKEN

        if not self._client_id or not self._access_token:
            raise ValueError(
                "Set DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN env vars (or in config.py)."
            )

    def start(self) -> None:
        """
        Open the WebSocket connection and start the live loop.
        Blocks the calling thread.
        """
        instruments = [
            (self._exchange_code(), self.security_id, self._marketfeed.Ticker)
        ]

        feed = self._marketfeed.DhanFeed(
            self._client_id,
            self._access_token,
            instruments,
        )

        print(f"[DhanWS] Connecting to Dhan feed for {self.security_id}…")

        while True:
            feed.run_forever()
            response = feed.get_data()

            if response and "LTP" in response:
                ltp = float(response["LTP"])
                ts = dt.datetime.now()

                completed = self.aggregator.on_tick(ltp, ts)
                if completed is not None:
                    self.predictor.feed_candle(completed)

            time.sleep(0.05)  # small throttle to avoid busy-loop

    def _exchange_code(self) -> int:
        """Map exchange segment string to Dhan numeric code."""
        mapping = {
            "NSE_EQ": 1,
            "NSE_FNO": 2,
            "BSE_EQ": 3,
            "BSE_FNO": 4,
            "MCX": 5,
        }
        return mapping.get(self.exchange_segment, 1)


# ══════════════════════════════════════════════════════════════════════════════
# 4. Simulated live feed (for testing without Dhan)
# ══════════════════════════════════════════════════════════════════════════════

def simulate_live_feed(
    csv_path: str,
    model_path: str,
    candle_interval_sec: int = 300,
    delay: float = 0.0,
    on_signal: Optional[Callable] = None,
) -> None:
    """
    Replay a historical CSV as if it were a live tick stream.
    Useful for backtesting / demo without a Dhan account.

    Each row in the CSV is treated as a completed candle (no tick aggregation).
    """
    from data_loader import load_ohlc

    df = load_ohlc(csv_path)
    predictor = LivePredictor(model_path=model_path, on_signal=on_signal)

    print(f"[Simulator] Replaying {len(df)} candles from {csv_path}…\n")

    for i, row in df.iterrows():
        candle = row.to_dict()
        result = predictor.feed_candle(candle)
        if delay > 0:
            time.sleep(delay)


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run live / simulated inference.")
    sub = parser.add_subparsers(dest="mode")

    # --- Simulate mode ---
    sim = sub.add_parser("simulate", help="Replay a CSV as a live feed")
    sim.add_argument("csv", help="Path to OHLC CSV")
    sim.add_argument("model", help="Path to saved .keras/.h5 model")
    sim.add_argument("--delay", type=float, default=0.0, help="Seconds between candles")

    # --- Live mode ---
    live = sub.add_parser("live", help="Connect to Dhan WebSocket")
    live.add_argument("model", help="Path to saved .keras/.h5 model")
    live.add_argument("security_id", help="Dhan security ID")
    live.add_argument("--exchange", default="NSE_EQ")
    live.add_argument("--interval", type=int, default=300, help="Candle interval (sec)")

    args = parser.parse_args()

    if args.mode == "simulate":
        simulate_live_feed(args.csv, args.model, delay=args.delay)
    elif args.mode == "live":
        client = DhanWebSocketClient(
            model_path=args.model,
            security_id=args.security_id,
            exchange_segment=args.exchange,
            candle_interval_sec=args.interval,
        )
        client.start()
    else:
        parser.print_help()
