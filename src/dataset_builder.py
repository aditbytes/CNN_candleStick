"""
Phase 1D — Dataset Builder.

Orchestrates:
    data_loader  →  image_generator  →  labeler

to produce NumPy arrays (X, y) ready for the training pipeline.
Everything stays in memory — no images written to disk unless requested.
"""

import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config

from data_loader import chronological_split, create_windows, load_ohlc
from image_generator import to_normalized_array
from labeler import encode_labels, label_all_windows, compute_class_weights


def build_dataset_from_windows(
    windows: List[pd.DataFrame],
    verbose: bool = True,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Convert a list of OHLC windows into (X, y_encoded, raw_labels).

    X : float32 array of shape (N, H, W, 3) with pixels in [0,1]
    y : int64 array of shape (N,) — class indices
    raw_labels : list[str] — human-readable labels
    """
    # 1. Label every window
    raw_labels = label_all_windows(windows, verbose=verbose)

    # 2. Render every window to a normalised image array
    images = []
    iterator = tqdm(windows, desc="Rendering images", disable=not verbose)
    for w in iterator:
        img = to_normalized_array(w)
        images.append(img)

    X = np.stack(images, axis=0)  # (N, H, W, 3)
    y = encode_labels(raw_labels)  # (N,)

    if verbose:
        print(f"[dataset] X shape: {X.shape}  y shape: {y.shape}")

    return X, y, raw_labels


def build_full_dataset(
    csv_path: str,
    window_size: int = config.WINDOW_SIZE,
    stride: int = config.WINDOW_STRIDE,
    verbose: bool = True,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """
    End-to-end: CSV  →  chronological split  →  windowing  →  images + labels.

    Returns
    -------
    dict with keys "train", "val", "test", each mapping to (X, y_onehot).
    Also returns "class_weights" dict and "raw_labels_train" list.
    """
    import tensorflow as tf

    df = load_ohlc(csv_path)
    train_df, val_df, test_df = chronological_split(df)

    result = {}
    raw_labels_train = []

    for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        if len(split_df) < window_size:
            print(f"[dataset] WARNING: {split_name} has only {len(split_df)} rows — skipping")
            result[split_name] = (np.empty(0), np.empty(0))
            continue

        windows = create_windows(split_df, window_size=window_size, stride=stride)
        X, y, raw = build_dataset_from_windows(windows, verbose=verbose)

        # One-hot encode y for categorical crossentropy
        y_onehot = tf.keras.utils.to_categorical(y, num_classes=config.NUM_CLASSES)
        result[split_name] = (X, y_onehot)

        if split_name == "train":
            raw_labels_train = raw

    # Compute class weights from training labels
    cw = compute_class_weights(raw_labels_train) if raw_labels_train else {}
    result["class_weights"] = cw
    result["raw_labels_train"] = raw_labels_train

    return result


# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build image dataset from OHLC CSV.")
    parser.add_argument("csv", help="Path to OHLC CSV file")
    args = parser.parse_args()

    data = build_full_dataset(args.csv)
    for k in ["train", "val", "test"]:
        X, y = data[k]
        print(f"{k:6s}  X={X.shape}  y={y.shape}")
