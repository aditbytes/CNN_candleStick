#!/usr/bin/env python3
"""
run_live.py — One-command live inference entry point.

Usage:
    # Simulate with a CSV (backtest / demo)
    python run_live.py --simulate --csv data/raw/RELIANCE_NS.csv

    # Connect to Dhan WebSocket (live trading)
    python run_live.py --security-id 1333 --exchange NSE_EQ

    # Custom model path
    python run_live.py --simulate --csv data.csv --model models/my_model.keras
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import config


def main():
    parser = argparse.ArgumentParser(
        description="Run live / simulated candlestick pattern inference."
    )
    parser.add_argument(
        "--model",
        default=os.path.join(config.MODEL_DIR, "candlestick_cnn.keras"),
        help="Path to saved .keras/.h5 model file.",
    )

    # --- Simulation mode ---
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Replay a CSV as a simulated live feed.",
    )
    parser.add_argument("--csv", default=None, help="CSV file for simulation mode.")
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Seconds to sleep between simulated candles.",
    )

    # --- Live mode ---
    parser.add_argument(
        "--security-id",
        default=None,
        help="Dhan security ID for live WebSocket feed.",
    )
    parser.add_argument("--exchange", default="NSE_EQ", help="Exchange segment.")
    parser.add_argument(
        "--interval",
        type=int,
        default=300,
        help="Candle aggregation interval in seconds (default 300 = 5 min).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=config.PREDICTION_THRESHOLD,
        help="Minimum confidence to trigger an alert.",
    )

    args = parser.parse_args()

    # Override threshold in config
    config.PREDICTION_THRESHOLD = args.threshold

    if not os.path.isfile(args.model):
        print(f"ERROR: Model not found at {args.model}")
        print("Train first:  python run_train.py")
        sys.exit(1)

    if args.simulate:
        # ── Simulation mode ───────────────────────────────────────────────
        if not args.csv:
            print("ERROR: --csv is required for simulation mode.")
            sys.exit(1)

        from live_inference import simulate_live_feed

        print("=" * 70)
        print("SIMULATION MODE — replaying historical data")
        print("=" * 70)
        simulate_live_feed(
            csv_path=args.csv,
            model_path=args.model,
            delay=args.delay,
        )

    elif args.security_id:
        # ── Live mode ─────────────────────────────────────────────────────
        from live_inference import DhanWebSocketClient

        print("=" * 70)
        print("LIVE MODE — connecting to Dhan WebSocket")
        print("=" * 70)

        client = DhanWebSocketClient(
            model_path=args.model,
            security_id=args.security_id,
            exchange_segment=args.exchange,
            candle_interval_sec=args.interval,
        )
        client.start()

    else:
        parser.print_help()
        print("\nExamples:")
        print("  python run_live.py --simulate --csv data/raw/RELIANCE_NS.csv")
        print("  python run_live.py --security-id 1333 --exchange NSE_EQ")
        sys.exit(1)


if __name__ == "__main__":
    main()
