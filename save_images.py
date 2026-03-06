#!/usr/bin/env python3
"""
save_images.py — Save all generated candlestick chart images into
label-organised folders:

    data/images/
    ├── train/
    │   ├── hammer/
    │   │   ├── 0001.png
    │   │   └── ...
    │   ├── doji/
    │   ├── no_pattern/
    │   └── ...
    ├── val/
    │   └── ...
    └── test/
        └── ...

Usage:
    python save_images.py
    python save_images.py --csv path/to/ohlc.csv
    python save_images.py --ticker SBIN.NS --stride 2
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import config
from data_loader import load_ohlc, download_sample_data, chronological_split, create_windows
from image_generator import save_image
from labeler import label_all_windows

from tqdm import tqdm
from collections import Counter


def save_all_images(
    csv_path: str,
    output_root: str = config.IMAGES_DIR,
    window_size: int = config.WINDOW_SIZE,
    stride: int = config.WINDOW_STRIDE,
) -> None:
    """
    Load CSV → split chronologically → window → label → render & save PNGs
    into  output_root/<split>/<label>/NNNN.png
    """
    df = load_ohlc(csv_path)
    train_df, val_df, test_df = chronological_split(df)

    for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        if len(split_df) < window_size:
            print(f"⚠  {split_name}: only {len(split_df)} rows — skipping")
            continue

        print(f"\n{'='*60}")
        print(f"  {split_name.upper()} split  ({len(split_df)} rows)")
        print(f"{'='*60}")

        windows = create_windows(split_df, window_size=window_size, stride=stride)
        labels = label_all_windows(windows, verbose=True)

        # Track per-label counters for filenames
        label_counters: dict[str, int] = Counter()

        for window_df, label in tqdm(
            zip(windows, labels),
            total=len(windows),
            desc=f"Saving {split_name} images",
        ):
            label_counters[label] += 1
            idx = label_counters[label]

            folder = os.path.join(output_root, split_name, label)
            os.makedirs(folder, exist_ok=True)

            filename = f"{idx:05d}.png"
            save_image(window_df, os.path.join(folder, filename))

        # Summary
        print(f"\n  {split_name} — saved {len(windows)} images:")
        for lbl, cnt in sorted(label_counters.items(), key=lambda x: -x[1]):
            print(f"    {lbl:30s}  {cnt:>6d}")

    print(f"\n✅  All images saved to: {output_root}/")


def main():
    parser = argparse.ArgumentParser(
        description="Save candlestick chart images into label-organised folders."
    )
    parser.add_argument(
        "--csv",
        default=None,
        help="Path to OHLC CSV. If omitted, downloads sample data.",
    )
    parser.add_argument(
        "--ticker",
        default="RELIANCE.NS",
        help="Yahoo Finance ticker (used if --csv is omitted).",
    )
    parser.add_argument(
        "--start-date",
        default="2015-01-01",
        help="Start date for download.",
    )
    parser.add_argument("--stride", type=int, default=config.WINDOW_STRIDE)
    parser.add_argument("--window-size", type=int, default=config.WINDOW_SIZE)
    args = parser.parse_args()

    # Resolve CSV
    csv_path = args.csv
    if csv_path is None:
        print(f"No CSV provided — downloading {args.ticker}…\n")
        download_sample_data(ticker=args.ticker, start=args.start_date)
        csv_path = os.path.join(
            config.RAW_DATA_DIR,
            f"{args.ticker.replace('.', '_')}.csv",
        )

    if not os.path.isfile(csv_path):
        print(f"ERROR: CSV not found at {csv_path}")
        sys.exit(1)

    save_all_images(
        csv_path=csv_path,
        window_size=args.window_size,
        stride=args.stride,
    )


if __name__ == "__main__":
    main()
