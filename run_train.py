#!/usr/bin/env python3
"""
run_train.py — One-command training entry point.

Usage:
    # Download sample data and train
    python run_train.py

    # Train on your own CSV
    python run_train.py --csv path/to/ohlc.csv

    # Custom hyperparameters
    python run_train.py --csv data.csv --epochs 100 --batch-size 64 --ticker SBIN.NS
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import config
from data_loader import download_sample_data
from trainer import train


def main():
    parser = argparse.ArgumentParser(
        description="Train the CNN Candlestick Pattern Recognizer."
    )
    parser.add_argument(
        "--csv",
        default=None,
        help="Path to OHLC CSV. If omitted, downloads sample data via yfinance.",
    )
    parser.add_argument(
        "--ticker",
        default="RELIANCE.NS",
        help="Yahoo Finance ticker to download if --csv is not provided.",
    )
    parser.add_argument(
        "--start-date",
        default="2015-01-01",
        help="Start date for data download (YYYY-MM-DD).",
    )
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument(
        "--no-class-weights",
        action="store_true",
        help="Disable balanced class weights.",
    )
    args = parser.parse_args()

    # ── Resolve CSV path ──────────────────────────────────────────────────
    csv_path = args.csv
    if csv_path is None:
        print(f"No CSV provided — downloading {args.ticker} from Yahoo Finance…\n")
        df = download_sample_data(
            ticker=args.ticker,
            start=args.start_date,
        )
        csv_path = os.path.join(
            config.RAW_DATA_DIR,
            f"{args.ticker.replace('.', '_')}.csv",
        )

    if not os.path.isfile(csv_path):
        print(f"ERROR: CSV not found at {csv_path}")
        sys.exit(1)

    # ── Train ─────────────────────────────────────────────────────────────
    result = train(
        csv_path=csv_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        use_class_weights=not args.no_class_weights,
    )

    print("\n" + "=" * 70)
    print("DONE")
    print(f"  Test accuracy : {result['test_accuracy']:.4f}")
    print(f"  Model saved to: models/candlestick_cnn.keras")
    print("=" * 70)


if __name__ == "__main__":
    main()
