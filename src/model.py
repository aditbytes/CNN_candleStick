"""
Phase 2 — The 2D CNN Architecture.

A sequential convolutional network designed to recognise candlestick pattern
shapes (wicks → edges, bodies → boxes) from $64 \\times 64 \\times 3$ chart images.

Layer stack (matching the design document):
    Input  →  Conv2D+ReLU  →  MaxPool  →  Conv2D+ReLU  →  MaxPool
           →  Flatten  →  Dense(128)+ReLU  →  Dropout(0.5)  →  Softmax

Two public helpers:
    build_model()    — returns a compiled tf.keras Model
    model_summary()  — prints the architecture
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers


def build_model(
    input_shape: tuple = (
        config.IMAGE_SIZE[0],
        config.IMAGE_SIZE[1],
        config.IMAGE_CHANNELS,
    ),
    num_classes: int = config.NUM_CLASSES,
    learning_rate: float = config.LEARNING_RATE,
) -> tf.keras.Model:
    """
    Build and compile the 2D CNN for candlestick pattern classification.

    Architecture
    ------------
    Input          : (64, 64, 3)
    Conv2D(32,3×3) + ReLU  →  (62, 62, 32)
    MaxPool(2×2)           →  (31, 31, 32)
    Conv2D(64,3×3) + ReLU  →  (29, 29, 64)
    MaxPool(2×2)           →  (14, 14, 64)
    Flatten                →  (12544,)
    Dense(128) + ReLU      →  (128,)
    Dropout(0.5)           →  (128,)
    Dense(num_classes, softmax) → (num_classes,)

    Returns
    -------
    Compiled tf.keras.Model ready for .fit()
    """

    model = models.Sequential(
        [
            # --- Block 1 ---------------------------------------------------
            layers.Input(shape=input_shape, name="chart_image"),
            layers.Conv2D(
                filters=config.CONV1_FILTERS,
                kernel_size=config.KERNEL_SIZE,
                activation="relu",
                name="conv1",
            ),
            layers.MaxPooling2D(pool_size=config.POOL_SIZE, name="pool1"),
            # --- Block 2 ---------------------------------------------------
            layers.Conv2D(
                filters=config.CONV2_FILTERS,
                kernel_size=config.KERNEL_SIZE,
                activation="relu",
                name="conv2",
            ),
            layers.MaxPooling2D(pool_size=config.POOL_SIZE, name="pool2"),
            # --- Classifier head -------------------------------------------
            layers.Flatten(name="flatten"),
            layers.Dense(config.DENSE_UNITS, activation="relu", name="dense1"),
            layers.Dropout(config.DROPOUT_RATE, name="dropout"),
            layers.Dense(num_classes, activation="softmax", name="output"),
        ]
    )

    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def model_summary() -> None:
    """Build the model and print its layer-by-layer summary."""
    model = build_model()
    model.summary()


# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    model_summary()
