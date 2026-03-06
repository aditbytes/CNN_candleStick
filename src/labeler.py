"""
Phase 1C — Algorithmic Labeling via TA-Lib.

Scans the *last few candles* of each rolling window to detect candlestick
patterns and assigns a ground-truth label for supervised training.

If multiple patterns fire, the strongest (highest absolute value) wins.
If nothing fires → "no_pattern".
"""

import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import talib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


# ──────────────────────────────────────────────────────────────────────────────
# Pattern detection on a single window
# ──────────────────────────────────────────────────────────────────────────────

def detect_patterns(window_df: pd.DataFrame) -> Dict[str, int]:
    """
    Run every configured TA-Lib candlestick function on the window.

    Returns
    -------
    dict  { pattern_label: signal_value }
        signal_value:  +100 for bullish, -100 for bearish, 0 for absent.
        Only non-zero entries are included.
    """
    o = window_df["Open"].values.astype(float)
    h = window_df["High"].values.astype(float)
    l = window_df["Low"].values.astype(float)
    c = window_df["Close"].values.astype(float)

    results: Dict[str, int] = {}

    for ta_func_name, label in config.PATTERN_MAP.items():
        func = getattr(talib, ta_func_name, None)
        if func is None:
            continue
        signal = func(o, h, l, c)
        # We only care about the last candle(s) of the window
        last_val = int(signal[-1])
        if last_val != 0:
            results[label] = last_val

    return results


def label_window(window_df: pd.DataFrame) -> str:
    """
    Assign a single string label to a window.

    Priority: the pattern with the highest absolute signal value.
    Tie-break: first alphabetically.
    If nothing fires → config.NO_PATTERN_LABEL.
    """
    pats = detect_patterns(window_df)
    if not pats:
        return config.NO_PATTERN_LABEL

    # Pick strongest signal
    best_label = max(pats, key=lambda k: abs(pats[k]))
    return best_label


# ──────────────────────────────────────────────────────────────────────────────
# Batch labeling for a full list of windows
# ──────────────────────────────────────────────────────────────────────────────

def label_all_windows(
    windows: List[pd.DataFrame],
    verbose: bool = True,
) -> List[str]:
    """
    Label every window in the list.

    Returns
    -------
    list[str]  — one label per window, aligned by index.
    """
    labels = [label_window(w) for w in windows]

    if verbose:
        from collections import Counter
        counts = Counter(labels)
        print("[labeler] Label distribution:")
        for lbl, cnt in sorted(counts.items(), key=lambda x: -x[1]):
            print(f"    {lbl:30s}  {cnt:>6d}")

    return labels


# ──────────────────────────────────────────────────────────────────────────────
# Encode labels to integer class indices (for Keras / PyTorch)
# ──────────────────────────────────────────────────────────────────────────────

def encode_labels(labels: List[str]) -> np.ndarray:
    """
    Convert string labels → integer class indices based on config.CLASS_NAMES.
    """
    label_to_idx = {name: idx for idx, name in enumerate(config.CLASS_NAMES)}
    encoded = np.array([label_to_idx[l] for l in labels], dtype=np.int64)
    return encoded


def decode_labels(indices: np.ndarray) -> List[str]:
    """Convert integer class indices back to string labels."""
    return [config.CLASS_NAMES[i] for i in indices]


# ──────────────────────────────────────────────────────────────────────────────
# Compute class weights for imbalanced training
# ──────────────────────────────────────────────────────────────────────────────

def compute_class_weights(labels: List[str]) -> Dict[int, float]:
    """
    Compute sklearn-style balanced class weights.
    Returns {class_index: weight} suitable for Keras model.fit(class_weight=...).
    """
    from sklearn.utils.class_weight import compute_class_weight

    encoded = encode_labels(labels)
    unique_classes = np.unique(encoded)

    weights = compute_class_weight("balanced", classes=unique_classes, y=encoded)
    weight_dict = {int(cls): float(w) for cls, w in zip(unique_classes, weights)}

    # Fill in missing classes with weight 1.0
    for idx in range(config.NUM_CLASSES):
        if idx not in weight_dict:
            weight_dict[idx] = 1.0

    return weight_dict


# ──────────────────────────────────────────────────────────────────────────────
# Quick smoke-test
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from data_loader import download_sample_data, create_windows

    df = download_sample_data("RELIANCE.NS", start="2020-01-01", end="2022-12-31")
    windows = create_windows(df)
    labels = label_all_windows(windows)
    encoded = encode_labels(labels)
    print(f"\nEncoded shape: {encoded.shape}, unique values: {np.unique(encoded)}")

    weights = compute_class_weights(labels)
    print(f"Class weights: {weights}")
