"""
Phase 1B — Image Generator.

Converts a window of OHLC candles into a clean candlestick chart image.

Two modes:
  • to_image_array()  → returns a NumPy uint8 array (H×W×3) — used for training/inference
  • save_image()      → writes to disk (only for debugging / visual inspection)

All rendering is done **in-memory** via mplfinance + BytesIO.
Axes, gridlines, volume, and ticks are stripped — only the pure candle shapes remain.
"""

import io
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend — no GUI windows

import matplotlib.pyplot as plt
import mplfinance as mpf
import numpy as np
import pandas as pd
from PIL import Image

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


# ──────────────────────────────────────────────────────────────────────────────
# Custom mplfinance style — black background, green/red candles, no clutter
# ──────────────────────────────────────────────────────────────────────────────

_CHART_STYLE = mpf.make_mpf_style(
    base_mpf_style="nightclouds",
    marketcolors=mpf.make_marketcolors(
        up=config.CANDLE_UP_COLOR,
        down=config.CANDLE_DOWN_COLOR,
        edge={"up": config.CANDLE_UP_COLOR, "down": config.CANDLE_DOWN_COLOR},
        wick={"up": config.CANDLE_UP_COLOR, "down": config.CANDLE_DOWN_COLOR},
        volume="in",
    ),
    facecolor=config.BACKGROUND_COLOR,
    edgecolor=config.BACKGROUND_COLOR,
    figcolor=config.BACKGROUND_COLOR,
    gridstyle="",
    gridcolor=config.BACKGROUND_COLOR,
    rc={
        "axes.edgecolor": config.BACKGROUND_COLOR,
        "axes.labelcolor": config.BACKGROUND_COLOR,
        "xtick.color": config.BACKGROUND_COLOR,
        "ytick.color": config.BACKGROUND_COLOR,
    },
)


# ──────────────────────────────────────────────────────────────────────────────
# Core rendering function
# ──────────────────────────────────────────────────────────────────────────────

def _render_to_buffer(
    window_df: pd.DataFrame,
    figsize: tuple = (1.5, 1.5),
    dpi: int = 64,
) -> io.BytesIO:
    """
    Render a candlestick chart for `window_df` into an in-memory PNG buffer.
    The DataFrame must contain Date, Open, High, Low, Close columns.
    """
    # mplfinance requires a DatetimeIndex
    plot_df = window_df.copy()
    plot_df.index = pd.DatetimeIndex(plot_df["Date"])
    plot_df = plot_df[["Open", "High", "Low", "Close"]]

    # Optional: include Volume if present
    if "Volume" in window_df.columns:
        plot_df["Volume"] = window_df["Volume"].values

    buf = io.BytesIO()

    # Tight layout, no axes decoration, no volume subplot
    mpf.plot(
        plot_df,
        type="candle",
        style=_CHART_STYLE,
        volume=False,
        axisoff=True,
        tight_layout=True,
        savefig=dict(fname=buf, dpi=dpi, bbox_inches="tight", pad_inches=0),
        figsize=figsize,
    )
    plt.close("all")
    buf.seek(0)
    return buf


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

def to_image_array(
    window_df: pd.DataFrame,
    image_size: tuple = config.IMAGE_SIZE,
) -> np.ndarray:
    """
    Convert a candle window DataFrame → (H, W, 3) uint8 NumPy array.

    Parameters
    ----------
    window_df : pd.DataFrame
        Must have columns Date, Open, High, Low, Close.
    image_size : tuple
        Target (height, width). Default from config.IMAGE_SIZE.

    Returns
    -------
    np.ndarray of shape (*image_size, 3), dtype uint8.
    """
    buf = _render_to_buffer(window_df)
    img = Image.open(buf).convert("RGB").resize(
        (image_size[1], image_size[0]), Image.LANCZOS
    )
    return np.array(img, dtype=np.uint8)


def to_normalized_array(
    window_df: pd.DataFrame,
    image_size: tuple = config.IMAGE_SIZE,
) -> np.ndarray:
    """
    Same as to_image_array but returns float32 pixels in [0, 1].
    Ready to feed directly into model.predict().
    """
    arr = to_image_array(window_df, image_size)
    return arr.astype(np.float32) / 255.0


def save_image(
    window_df: pd.DataFrame,
    save_path: str,
    image_size: tuple = config.IMAGE_SIZE,
) -> None:
    """Save the rendered chart to disk (PNG). For debugging only."""
    buf = _render_to_buffer(window_df)
    img = Image.open(buf).convert("RGB").resize(
        (image_size[1], image_size[0]), Image.LANCZOS
    )
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    img.save(save_path)


# ──────────────────────────────────────────────────────────────────────────────
# Quick smoke-test
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from data_loader import download_sample_data, create_windows

    df = download_sample_data("RELIANCE.NS", start="2023-01-01", end="2023-03-01")
    windows = create_windows(df, window_size=20, stride=5)

    # Render first window
    arr = to_image_array(windows[0])
    print(f"Image array shape: {arr.shape}, dtype: {arr.dtype}")

    # Save one sample to disk for visual inspection
    save_image(windows[0], os.path.join(config.IMAGES_DIR, "_sample.png"))
    print("Sample image saved ✓")
