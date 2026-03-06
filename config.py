"""
Central configuration for the CNN Candlestick Recognizer.
All hyperparameters, paths, and settings live here.
"""

import os

# ─── Project Paths ────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")           # Raw OHLC CSVs
IMAGES_DIR = os.path.join(DATA_DIR, "images")           # Generated chart images
MODEL_DIR = os.path.join(BASE_DIR, "models")             # Saved model weights
LOGS_DIR = os.path.join(BASE_DIR, "logs")                # Training logs

# ─── Data Engineering ─────────────────────────────────────────────────────────
WINDOW_SIZE = 20              # Number of candles per image window
WINDOW_STRIDE = 1             # Rolling window step size
IMAGE_SIZE = (64, 64)         # (height, width) in pixels — balance detail vs compute
IMAGE_CHANNELS = 3            # RGB

# ─── Candlestick Appearance ──────────────────────────────────────────────────
CANDLE_UP_COLOR = "#26a69a"   # Green for bullish candles
CANDLE_DOWN_COLOR = "#ef5350" # Red for bearish candles
BACKGROUND_COLOR = "black"    # Solid background — no distractions

# ─── TA-Lib Pattern Labels ───────────────────────────────────────────────────
# Map from TA-Lib function name → human-readable class name
# Patterns are checked on the *last few candles* of each window
PATTERN_MAP = {
    "CDLHAMMER":           "hammer",
    "CDLINVERTEDHAMMER":   "inverted_hammer",
    "CDLENGULFING":        "engulfing",
    "CDLMORNINGSTAR":      "morning_star",
    "CDLEVENINGSTAR":      "evening_star",
    "CDLDOJI":             "doji",
    "CDLHARAMI":           "harami",
    "CDLPIERCING":         "piercing",
    "CDLDARKCLOUDCOVER":   "dark_cloud_cover",
    "CDLSHOOTINGSTAR":     "shooting_star",
    "CDLSPINNINGTOP":      "spinning_top",
    "CDLMARUBOZU":         "marubozu",
    "CDLHANGINGMAN":       "hanging_man",
    "CDLTHREEWHITESOLDIERS": "three_white_soldiers",
    "CDLTHREEBLACKCROWS":  "three_black_crows",
}
NO_PATTERN_LABEL = "no_pattern"

# All class names (order matters — maps to softmax output indices)
CLASS_NAMES = sorted(PATTERN_MAP.values()) + [NO_PATTERN_LABEL]
NUM_CLASSES = len(CLASS_NAMES)

# ─── Chronological Data Split (CRITICAL — no future leaking) ─────────────────
TRAIN_END_DATE = "2021-12-31"       # Train: everything up to end of 2021
VAL_START_DATE = "2022-01-01"       # Validation: 2022
VAL_END_DATE = "2022-12-31"
TEST_START_DATE = "2023-01-01"      # Test: 2023 — present

# ─── CNN Model Hyperparameters ────────────────────────────────────────────────
CONV1_FILTERS = 32
CONV2_FILTERS = 64
DENSE_UNITS = 128
DROPOUT_RATE = 0.5
KERNEL_SIZE = (3, 3)
POOL_SIZE = (2, 2)

# ─── Training ────────────────────────────────────────────────────────────────
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 1e-3
EARLY_STOPPING_PATIENCE = 7
USE_CLASS_WEIGHTS = True           # Compensate for class imbalance

# ─── Live Inference (Dhan API) ────────────────────────────────────────────────
DHAN_CLIENT_ID = os.getenv("DHAN_CLIENT_ID", "")
DHAN_ACCESS_TOKEN = os.getenv("DHAN_ACCESS_TOKEN", "")
LIVE_CANDLE_INTERVAL = "5min"      # Aggregate ticks into 5-min candles
PREDICTION_THRESHOLD = 0.75        # Minimum confidence to trigger an alert/trade
LIVE_BUFFER_SIZE = WINDOW_SIZE     # Keep last N candles in memory


# ─── Ensure directories exist ────────────────────────────────────────────────
for _dir in [DATA_DIR, RAW_DATA_DIR, IMAGES_DIR, MODEL_DIR, LOGS_DIR]:
    os.makedirs(_dir, exist_ok=True)
