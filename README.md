# CNN Candlestick Pattern Recognizer

End-to-end ML system that **converts raw OHLC price data into candlestick chart images** and trains a **2D Convolutional Neural Network** to classify visual candlestick patterns — then runs **live inference** via the Dhan WebSocket API.

---

## Project Structure

```
CNN_candleStick/
├── config.py                  # All hyperparameters, paths, settings
├── requirements.txt
├── run_train.py               # One-command training entry point
├── run_live.py                # One-command live inference entry point
│
├── src/
│   ├── data_loader.py         # Phase 1A — OHLC loading, windowing, chrono split
│   ├── image_generator.py     # Phase 1B — Candle window → in-memory chart image
│   ├── labeler.py             # Phase 1C — TA-Lib pattern detection & labeling
│   ├── dataset_builder.py     # Phase 1D — Orchestrates loader+images+labels → arrays
│   ├── model.py               # Phase 2  — 2D CNN architecture (Keras Sequential)
│   ├── trainer.py             # Phase 3  — Training pipeline with callbacks
│   └── live_inference.py      # Phase 4  — Dhan WebSocket + live prediction loop
│
├── data/
│   ├── raw/                   # Raw OHLC CSVs
│   └── images/                # (debug only) rendered chart PNGs
│
├── models/                    # Saved .keras model weights
└── logs/                      # TensorBoard logs, training curves, confusion matrix
```

---

## Quick Start

### 1. Install Dependencies

```bash
# TA-Lib C library (required before pip install TA-Lib)
brew install ta-lib          # macOS
# sudo apt install libta-lib-dev  # Ubuntu/Debian

pip install -r requirements.txt
```

### 2. Download Sample Data & Train

```bash
python run_train.py
```

This will:
1. Download RELIANCE.NS historical data from Yahoo Finance
2. Split chronologically (Train ≤ 2021 | Val = 2022 | Test ≥ 2023)
3. Slice into 20-candle rolling windows
4. Label each window with TA-Lib pattern detection
5. Render each window as a 64×64 candlestick chart image (in memory)
6. Train the CNN with early stopping, class weights, and LR scheduling
7. Save the best model to `models/candlestick_cnn.keras`
8. Output training curves, confusion matrix, and classification report

### 3. Train on Your Own CSV

```bash
python run_train.py --csv path/to/your_ohlc.csv
```

CSV format: `Date, Open, High, Low, Close, Volume` (Volume optional).

### 4. Run Live Inference (Dhan WebSocket)

```bash
export DHAN_CLIENT_ID="your_client_id"
export DHAN_ACCESS_TOKEN="your_access_token"

python run_live.py --security-id 1333 --exchange NSE_EQ
```

### 5. Simulate Live Feed (Backtest Mode)

```bash
python run_live.py --simulate --csv data/raw/RELIANCE_NS.csv
```

---

## Architecture

### CNN Model (64×64×3 input)

| Layer | Output Shape | Purpose |
|-------|-------------|---------|
| Input | 64 × 64 × 3 | RGB chart image |
| Conv2D(32, 3×3) + ReLU | 62 × 62 × 32 | Detect edges (wicks) and lines |
| MaxPool(2×2) | 31 × 31 × 32 | Downsample, keep prominent features |
| Conv2D(64, 3×3) + ReLU | 29 × 29 × 64 | Complex body–wick relationships |
| MaxPool(2×2) | 14 × 14 × 64 | Further downsample |
| Flatten | 12,544 | 2D → 1D |
| Dense(128) + ReLU | 128 | Learn pattern combinations |
| Dropout(0.5) | 128 | Prevent overfitting |
| Softmax | 16 | Probability per pattern class |

### Supported Patterns (15 + no_pattern)

Hammer · Inverted Hammer · Engulfing · Morning Star · Evening Star · Doji · Harami · Piercing · Dark Cloud Cover · Shooting Star · Spinning Top · Marubozu · Hanging Man · Three White Soldiers · Three Black Crows · No Pattern

---

## Key Design Decisions

| Concern | Solution |
|---------|----------|
| **No future leaking** | Chronological split only (train ≤ 2021, val = 2022, test ≥ 2023) |
| **Class imbalance** | Balanced class weights via sklearn |
| **Live latency** | In-memory rendering via `BytesIO` — zero disk I/O |
| **Overfitting** | Dropout 0.5 + early stopping + LR reduction |
| **Label quality** | TA-Lib algorithmic ground truth (the CNN learns fuzzy visual shapes) |

---

## Configuration

All tuneable parameters are in `config.py`:

- `WINDOW_SIZE` — candles per image (default: 20)
- `IMAGE_SIZE` — pixel dimensions (default: 64×64)
- `EPOCHS`, `BATCH_SIZE`, `LEARNING_RATE`
- `PREDICTION_THRESHOLD` — minimum confidence for live alerts
- `PATTERN_MAP` — which TA-Lib patterns to detect

---

## License

MIT
