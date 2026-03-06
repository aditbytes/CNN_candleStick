"""
FastAPI REST API for Candlestick Pattern Recognition.

Endpoints:
    POST /predict/image      - Upload a candlestick chart image for classification
    POST /predict/ohlc       - Send OHLC JSON data, render + classify in one step
    GET  /health             - Health check
    GET  /classes            - List all pattern class names
"""

import io
import os
import sys
import time

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional

# -- Project imports -----------------------------------------------------------
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import config

import tensorflow as tf
from PIL import Image


# -- Global model reference ----------------------------------------------------
_model: Optional[tf.keras.Model] = None


def _load_model():
    global _model
    model_path = os.path.join(config.MODEL_DIR, "candlestick_cnn.keras")
    if not os.path.isfile(model_path):
        raise RuntimeError(f"Model file not found at {model_path}")
    print("[API] Loading model...")
    _model = tf.keras.models.load_model(model_path)
    dummy = np.zeros(
        (1, *config.IMAGE_SIZE, config.IMAGE_CHANNELS), dtype=np.float32
    )
    _model.predict(dummy, verbose=0)
    print("[API] Model loaded and warmed up")


# Load model eagerly in the main thread (before uvicorn starts serving)
_load_model()


# -- App -----------------------------------------------------------------------
app = FastAPI(
    title="Candlestick Pattern Recognition API",
    description="Upload candlestick chart images or OHLC data to detect patterns using a CNN.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==============================================================================
# Request / Response schemas
# ==============================================================================

class OHLCCandle(BaseModel):
    Date: str = Field(..., description="ISO date string, e.g. '2023-06-15'")
    Open: float
    High: float
    Low: float
    Close: float
    Volume: Optional[float] = None


class OHLCRequest(BaseModel):
    candles: List[OHLCCandle] = Field(
        ...,
        description=f"List of {config.WINDOW_SIZE} OHLC candles (oldest first).",
        min_length=config.WINDOW_SIZE,
    )


class PredictionResult(BaseModel):
    pattern: str = Field(..., description="Predicted pattern name")
    confidence: float = Field(..., description="Softmax confidence score (0-1)")
    all_probabilities: dict = Field(
        ..., description="Mapping of class name to probability"
    )
    inference_time_ms: float = Field(..., description="Inference time in milliseconds")


# ==============================================================================
# Endpoints -- sync def so FastAPI runs them in a threadpool (no event-loop blocking)
# ==============================================================================

@app.get("/health")
def health():
    """Health check."""
    return {
        "status": "healthy",
        "model_loaded": _model is not None,
        "num_classes": config.NUM_CLASSES,
        "class_names": config.CLASS_NAMES,
    }


@app.get("/classes")
def list_classes():
    """Return the ordered list of pattern class names."""
    return {"classes": config.CLASS_NAMES, "count": config.NUM_CLASSES}


@app.post("/predict/image", response_model=PredictionResult)
def predict_from_image(file: UploadFile = File(...)):
    """Upload a candlestick chart image (PNG/JPG) for classification."""
    if file.content_type not in ("image/png", "image/jpeg", "image/jpg"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported type: {file.content_type}. Use PNG or JPEG.",
        )

    try:
        contents = file.file.read()
        img = Image.open(io.BytesIO(contents)).convert("RGB")
        img = img.resize(
            (config.IMAGE_SIZE[1], config.IMAGE_SIZE[0]), Image.LANCZOS
        )
        arr = np.array(img, dtype=np.float32) / 255.0
        batch = np.expand_dims(arr, axis=0)

        t0 = time.perf_counter()
        probs = _model.predict(batch, verbose=0)[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000

        top_idx = int(np.argmax(probs))
        return PredictionResult(
            pattern=config.CLASS_NAMES[top_idx],
            confidence=round(float(probs[top_idx]), 4),
            all_probabilities={
                name: round(float(p), 4)
                for name, p in zip(config.CLASS_NAMES, probs)
            },
            inference_time_ms=round(elapsed_ms, 2),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/ohlc", response_model=PredictionResult)
def predict_from_ohlc(request: OHLCRequest):
    """Send OHLC candle data as JSON. Renders chart in-memory and classifies."""
    from image_generator import to_normalized_array

    try:
        candles = request.candles[-config.WINDOW_SIZE :]
        records = [c.model_dump() for c in candles]
        df = pd.DataFrame(records)
        df["Date"] = pd.to_datetime(df["Date"])

        img_arr = to_normalized_array(df)
        batch = np.expand_dims(img_arr, axis=0)

        t0 = time.perf_counter()
        probs = _model.predict(batch, verbose=0)[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000

        top_idx = int(np.argmax(probs))
        return PredictionResult(
            pattern=config.CLASS_NAMES[top_idx],
            confidence=round(float(probs[top_idx]), 4),
            all_probabilities={
                name: round(float(p), 4)
                for name, p in zip(config.CLASS_NAMES, probs)
            },
            inference_time_ms=round(elapsed_ms, 2),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ==============================================================================
# Local dev entry point
# ==============================================================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
