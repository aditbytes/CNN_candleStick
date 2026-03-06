"""
Phase 1A — Data Engineering: Windowing & Loading OHLC Data.

Handles:
  • Loading raw CSV / downloading sample data
  • Slicing into fixed-size rolling windows
  • Chronological train/val/test splitting (NO random shuffle!)
"""

import os
import datetime as dt
from typing import List, Tuple

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


# ──────────────────────────────────────────────────────────────────────────────
# 1. Load OHLC data
# ──────────────────────────────────────────────────────────────────────────────

def load_ohlc(csv_path: str) -> pd.DataFrame:
    """
    Load a CSV with columns: Date, Open, High, Low, Close, Volume (optional).
    Returns a DataFrame indexed by datetime and sorted chronologically.
    """
    df = pd.read_csv(csv_path, parse_dates=["Date"])
    df.sort_values("Date", inplace=True)
    df.reset_index(drop=True, inplace=True)

    required = {"Date", "Open", "High", "Low", "Close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {missing}")

    return df


def download_sample_data(
    ticker: str = "RELIANCE.NS",
    start: str = "2015-01-01",
    end: str | None = None,
) -> pd.DataFrame:
    """
    Download historical OHLC from Yahoo Finance via yfinance.
    Saves to data/raw/<ticker>.csv and returns the DataFrame.
    """
    import yfinance as yf

    if end is None:
        end = dt.datetime.now().strftime("%Y-%m-%d")

    data = yf.download(ticker, start=start, end=end, auto_adjust=True)
    data.reset_index(inplace=True)

    # Flatten multi-level columns if present (yfinance >= 0.2)
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = [col[0] if col[1] == "" else col[0] for col in data.columns]

    save_path = os.path.join(config.RAW_DATA_DIR, f"{ticker.replace('.', '_')}.csv")
    data.to_csv(save_path, index=False)
    print(f"[data_loader] Saved {len(data)} rows → {save_path}")
    return data


# ──────────────────────────────────────────────────────────────────────────────
# 2. Rolling-window slicing
# ──────────────────────────────────────────────────────────────────────────────

def create_windows(
    df: pd.DataFrame,
    window_size: int = config.WINDOW_SIZE,
    stride: int = config.WINDOW_STRIDE,
) -> List[pd.DataFrame]:
    """
    Slice OHLC DataFrame into overlapping windows of `window_size` candles.
    Each window is a mini-DataFrame containing exactly `window_size` rows.
    """
    windows = []
    for start_idx in range(0, len(df) - window_size + 1, stride):
        window = df.iloc[start_idx : start_idx + window_size].copy()
        windows.append(window)
    print(f"[data_loader] Created {len(windows)} windows (size={window_size}, stride={stride})")
    return windows


# ──────────────────────────────────────────────────────────────────────────────
# 3. Chronological split (CRITICAL — no future leaking)
# ──────────────────────────────────────────────────────────────────────────────

def chronological_split(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split data strictly by date to prevent information leakage.
        Train:      everything ≤ TRAIN_END_DATE
        Validation: VAL_START_DATE  … VAL_END_DATE
        Test:       ≥ TEST_START_DATE
    """
    train = df[df["Date"] <= config.TRAIN_END_DATE].copy()
    val = df[
        (df["Date"] >= config.VAL_START_DATE) & (df["Date"] <= config.VAL_END_DATE)
    ].copy()
    test = df[df["Date"] >= config.TEST_START_DATE].copy()

    print(
        f"[data_loader] Chronological split → "
        f"Train: {len(train)} | Val: {len(val)} | Test: {len(test)}"
    )
    return train, val, test


# ──────────────────────────────────────────────────────────────────────────────
# Quick CLI smoke-test
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Download sample data and demonstrate windowing
    df = download_sample_data("RELIANCE.NS")
    train_df, val_df, test_df = chronological_split(df)
    windows = create_windows(train_df)
    print(f"First window dates: {windows[0]['Date'].iloc[0]} → {windows[0]['Date'].iloc[-1]}")
