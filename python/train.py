"""
train.py

Trains a small CNN traffic-sign classifier on the dataset produced by
generate_dataset.py, evaluates it with accuracy / precision / recall /
confusion matrix, and exports the trained model to ONNX so the C++
inference engine (cpp/) can load it via OpenCV's DNN module.

Usage:
    python3 train.py [--epochs 15] [--batch-size 32]
"""
import os
import argparse
import json
import numpy as np
import cv2

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
)

HERE = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(HERE, "dataset")
MODELS_DIR = os.path.join(os.path.dirname(HERE), "models")
IMG_SIZE = 32

CLASSES = [
    "speed_limit_30",
    "speed_limit_60",
    "stop",
    "yield",
    "no_entry",
    "priority_road",
]


def load_split(split):
    """Loads a split directly with OpenCV (keeps preprocessing.py-style
    conventions -- BGR read, explicit resize -- rather than relying on a
    framework loader, so the exact same pixel pipeline can be mirrored in C++)."""
    X, y = [], []
    split_dir = os.path.join(DATASET_DIR, split)
    for label_idx, cls in enumerate(CLASSES):
        cls_dir = os.path.join(split_dir, cls)
        for fname in sorted(os.listdir(cls_dir)):
            img = cv2.imread(os.path.join(cls_dir, fname))
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # match C++ inference preprocessing
            X.append(img)
            y.append(label_idx)
    X = np.array(X, dtype=np.float32) / 255.0
    y = np.array(y, dtype=np.int64)
    return X, y


def build_model(num_classes):
    model = keras.Sequential([
        layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),

        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),          # 32x32 -> 16x16

        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),          # 16x16 -> 8x8

        layers.Conv2D(128, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),          # 8x8 -> 4x4

        # GlobalAveragePooling2D instead of Flatten(): produces a statically-shaped
        # tensor in the exported ONNX graph. Flatten's dynamic reshape (Shape->Gather->
        # Concat->Reshape) trips up older OpenCV DNN ONNX importers (pre-4.7ish),
        # which is exactly the runtime the C++ inference engine targets.
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation="softmax"),
    ], name="traffic_sign_cnn")
    return model


def plot_confusion_matrix(cm, class_names, out_path):
    """Renders the confusion matrix to a PNG with OpenCV so we don't need
    a matplotlib dependency just for one plot."""
    cell = 70
    margin = 160
    n = len(class_names)
    size = margin + cell * n
    canvas = np.full((size, size, 3), 255, dtype=np.uint8)

    max_val = max(1, cm.max())
    for i in range(n):
        for j in range(n):
            val = cm[i, j]
            intensity = int(255 - 200 * (val / max_val))
            color = (intensity, intensity, 255) if i == j else (intensity, intensity, intensity)
            y0, x0 = margin + i * cell, margin + j * cell
            cv2.rectangle(canvas, (x0, y0), (x0 + cell, y0 + cell), color, -1)
            cv2.rectangle(canvas, (x0, y0), (x0 + cell, y0 + cell), (180, 180, 180), 1)
            text_color = (0, 0, 0) if intensity > 120 else (255, 255, 255)
            cv2.putText(canvas, str(val), (x0 + cell // 2 - 8, y0 + cell // 2 + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, text_color, 1, cv2.LINE_AA)

    for i, name in enumerate(class_names):
        y0 = margin + i * cell
        cv2.putText(canvas, name, (5, y0 + cell // 2 + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
        x0 = margin + i * cell
        # vertical-ish label along the top (simple rotation via small font, kept short)
        cv2.putText(canvas, name[:10], (x0 + 2, margin - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1, cv2.LINE_AA)

    cv2.putText(canvas, "Predicted ->", (margin, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Actual", (5, margin - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, canvas)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    os.makedirs(MODELS_DIR, exist_ok=True)

    print("[train] loading dataset splits...")
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")
    X_test, y_test = load_split("test")
    print(f"[train] train={X_train.shape} val={X_val.shape} test={X_test.shape}")

    model = build_model(len(CLASSES))
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3),
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=2,
    )

    # ---- Evaluation on held-out test set ----
    print("\n[train] evaluating on test set...")
    y_prob = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)

    acc = accuracy_score(y_test, y_pred)
    precision_macro = precision_score(y_test, y_pred, average="macro", zero_division=0)
    recall_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=CLASSES, zero_division=0)

    print(f"\n[train] Test accuracy:  {acc:.4f}")
    print(f"[train] Test precision (macro): {precision_macro:.4f}")
    print(f"[train] Test recall (macro):    {recall_macro:.4f}")
    print(f"[train] Test F1 (macro):        {f1_macro:.4f}")
    print("\n[train] Per-class report:\n" + report)
    print("[train] Confusion matrix:\n" + str(cm))

    metrics = {
        "test_accuracy": float(acc),
        "test_precision_macro": float(precision_macro),
        "test_recall_macro": float(recall_macro),
        "test_f1_macro": float(f1_macro),
        "confusion_matrix": cm.tolist(),
        "classes": CLASSES,
        "epochs_trained": len(history.history["loss"]),
    }
    with open(os.path.join(MODELS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    plot_confusion_matrix(cm, CLASSES, os.path.join(MODELS_DIR, "confusion_matrix.png"))

    # ---- Save model + labels ----
    keras_path = os.path.join(MODELS_DIR, "traffic_sign_cnn.keras")
    model.save(keras_path)
    print(f"[train] saved Keras model to {keras_path}")

    with open(os.path.join(MODELS_DIR, "class_labels.txt"), "w") as f:
        f.write("\n".join(CLASSES) + "\n")

    print("[train] done.")


if __name__ == "__main__":
    main()
