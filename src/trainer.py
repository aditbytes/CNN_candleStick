"""
Phase 3 — Training Pipeline.

Handles:
    • Building the dataset from a CSV
    • Compiling & fitting the 2D CNN
    • Chronological train/val/test evaluation
    • Class-weight balancing
    • TensorBoard logging & early stopping
    • Saving the best model (.keras / .h5)
    • Plotting training curves & confusion matrix
"""

import os
import sys
import datetime as dt
from typing import Dict, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config

import tensorflow as tf
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    TensorBoard,
    ReduceLROnPlateau,
)

from model import build_model
from dataset_builder import build_full_dataset


# ──────────────────────────────────────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────────────────────────────────────

def train(
    csv_path: str,
    epochs: int = config.EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    use_class_weights: bool = config.USE_CLASS_WEIGHTS,
    model_save_name: str = "candlestick_cnn",
    verbose: bool = True,
) -> Dict:
    """
    Full training run: data → model → fit → evaluate → save.

    Parameters
    ----------
    csv_path : str
        Path to the OHLC CSV.
    epochs : int
        Maximum training epochs (early stopping may terminate sooner).
    batch_size : int
        Mini-batch size.
    use_class_weights : bool
        If True, apply balanced class weights to counteract imbalance.
    model_save_name : str
        Filename stem for the saved model (no extension).

    Returns
    -------
    dict with keys: model, history, test_loss, test_accuracy
    """

    # ── 1. Build dataset ──────────────────────────────────────────────────
    print("=" * 70)
    print("STEP 1 / 4 — Building dataset (this may take a while)…")
    print("=" * 70)

    data = build_full_dataset(csv_path, verbose=verbose)
    X_train, y_train = data["train"]
    X_val, y_val = data["val"]
    X_test, y_test = data["test"]
    class_weights = data["class_weights"] if use_class_weights else None

    if X_train.size == 0:
        raise RuntimeError("Training set is empty — check your CSV date range.")

    print(f"\nTrain : {X_train.shape[0]:>6d} samples")
    print(f"Val   : {X_val.shape[0]:>6d} samples")
    print(f"Test  : {X_test.shape[0]:>6d} samples")
    if class_weights:
        print(f"Class weights: {class_weights}")

    # ── 2. Build model ────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("STEP 2 / 4 — Building CNN…")
    print("=" * 70)

    model = build_model()
    model.summary()

    # ── 3. Callbacks ──────────────────────────────────────────────────────
    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = os.path.join(config.LOGS_DIR, f"run_{timestamp}")
    model_path = os.path.join(config.MODEL_DIR, f"{model_save_name}.keras")

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=config.EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=model_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
        TensorBoard(log_dir=log_dir, histogram_freq=1),
    ]

    # ── 4. Fit ────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("STEP 3 / 4 — Training…")
    print("=" * 70)

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1 if verbose else 2,
    )

    # ── 5. Evaluate on test set ───────────────────────────────────────────
    print("\n" + "=" * 70)
    print("STEP 4 / 4 — Evaluating on test set…")
    print("=" * 70)

    test_loss, test_acc = 0.0, 0.0
    if X_test.size > 0:
        test_loss, test_acc = model.evaluate(X_test, y_test, verbose=1)
        print(f"\n✦ Test Loss:     {test_loss:.4f}")
        print(f"✦ Test Accuracy: {test_acc:.4f}")
    else:
        print("⚠ No test data available.")

    # ── Save training curves ──────────────────────────────────────────────
    _plot_training_curves(history, save_dir=config.LOGS_DIR)

    # ── Save confusion matrix ─────────────────────────────────────────────
    if X_test.size > 0:
        _plot_confusion_matrix(model, X_test, y_test, save_dir=config.LOGS_DIR)

    print(f"\n✅  Model saved → {model_path}")
    print(f"📊  Logs saved  → {log_dir}")

    return {
        "model": model,
        "history": history,
        "test_loss": test_loss,
        "test_accuracy": test_acc,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Plotting helpers
# ──────────────────────────────────────────────────────────────────────────────

def _plot_training_curves(history, save_dir: str) -> None:
    """Save loss & accuracy curves to PNGs."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Loss
    ax1.plot(history.history["loss"], label="Train Loss")
    ax1.plot(history.history["val_loss"], label="Val Loss")
    ax1.set_title("Loss")
    ax1.set_xlabel("Epoch")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy
    ax2.plot(history.history["accuracy"], label="Train Acc")
    ax2.plot(history.history["val_accuracy"], label="Val Acc")
    ax2.set_title("Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    path = os.path.join(save_dir, "training_curves.png")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"[trainer] Training curves → {path}")


def _plot_confusion_matrix(
    model: tf.keras.Model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    save_dir: str,
) -> None:
    """Save a confusion matrix heatmap."""
    from sklearn.metrics import confusion_matrix, classification_report

    y_pred = model.predict(X_test, verbose=0)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true_classes = np.argmax(y_test, axis=1)

    all_labels = list(range(config.NUM_CLASSES))

    # Classification report
    report = classification_report(
        y_true_classes,
        y_pred_classes,
        labels=all_labels,
        target_names=config.CLASS_NAMES,
        zero_division=0,
    )
    print("\n" + report)
    report_path = os.path.join(save_dir, "classification_report.txt")
    with open(report_path, "w") as f:
        f.write(report)

    # Confusion matrix plot
    cm = confusion_matrix(y_true_classes, y_pred_classes, labels=all_labels)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_title("Confusion Matrix")
    fig.colorbar(im, ax=ax)

    tick_marks = range(len(config.CLASS_NAMES))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(config.CLASS_NAMES, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(config.CLASS_NAMES, fontsize=7)
    ax.set_ylabel("True")
    ax.set_xlabel("Predicted")

    path = os.path.join(save_dir, "confusion_matrix.png")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"[trainer] Confusion matrix → {path}")


# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train the Candlestick CNN.")
    parser.add_argument("csv", help="Path to OHLC CSV file")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--no-class-weights", action="store_true")
    args = parser.parse_args()

    result = train(
        csv_path=args.csv,
        epochs=args.epochs,
        batch_size=args.batch_size,
        use_class_weights=not args.no_class_weights,
    )
