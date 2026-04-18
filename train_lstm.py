"""
train_lstm.py
─────────────
Train the BiLSTM model on the same augmented RAVDESS features.
Features are transposed from (120, 130) → (130, 120) for LSTM input.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import tensorflow as tf

from config import (
    OUTPUT_DIR, EMOTIONS,
    TEST_SIZE, VAL_SIZE, BATCH_SIZE, EPOCHS, RANDOM_STATE
)
from data_loader import load_ravdess
from model_lstm import build_lstm

LSTM_MODEL_PATH = os.path.join(OUTPUT_DIR, "ser_lstm_model.h5")

np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)

# ── 1. Load data ──────────────────────────────────────────────────────────
print("\n=== Loading RAVDESS dataset ===")
X, y = load_ravdess()

# X shape: (N, 120, 130, 1) → LSTM needs (N, 130, 120)
X_lstm = X[:, :, :, 0].transpose(0, 2, 1)   # (N, 130, 120)
print(f"LSTM input shape: {X_lstm.shape}")

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X_lstm, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
)
val_fraction = VAL_SIZE / (1 - TEST_SIZE)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train,
    test_size=val_fraction, stratify=y_train, random_state=RANDOM_STATE
)
print(f"Train: {len(X_train)}  |  Val: {len(X_val)}  |  Test: {len(X_test)}")


# ── 2. Build model ────────────────────────────────────────────────────────
print("\n=== Building BiLSTM model ===")
model = build_lstm()
model.summary()


# ── 3. Callbacks ──────────────────────────────────────────────────────────
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        LSTM_MODEL_PATH, monitor="val_accuracy",
        save_best_only=True, verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=10,
        restore_best_weights=True, verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5,
        patience=5, min_lr=1e-6, verbose=1
    ),
]


# ── 4. Train ──────────────────────────────────────────────────────────────
print("\n=== Training BiLSTM ===")
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    verbose=1,
)


# ── 5. Evaluate ────────────────────────────────────────────────────────────
print("\n=== Evaluation on Test Set ===")
y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
acc = accuracy_score(y_test, y_pred)
print(f"\n✅  LSTM Test Accuracy: {acc * 100:.2f}%\n")
print(classification_report(y_test, y_pred, target_names=EMOTIONS))


# ── 6. Plots ───────────────────────────────────────────────────────────────
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Purples",
            xticklabels=EMOTIONS, yticklabels=EMOTIONS)
plt.title(f"BiLSTM Confusion Matrix  (Acc: {acc*100:.1f}%)")
plt.ylabel("True"); plt.xlabel("Predicted")
plt.tight_layout()
cm_path = os.path.join(OUTPUT_DIR, "lstm_confusion_matrix.png")
plt.savefig(cm_path, dpi=150); plt.close()
print(f"Saved: {cm_path}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history.history["accuracy"],     label="Train")
axes[0].plot(history.history["val_accuracy"], label="Val")
axes[0].set_title("BiLSTM Accuracy"); axes[0].legend(); axes[0].grid(True, alpha=0.3)
axes[1].plot(history.history["loss"],     label="Train")
axes[1].plot(history.history["val_loss"], label="Val")
axes[1].set_title("BiLSTM Loss"); axes[1].legend(); axes[1].grid(True, alpha=0.3)
plt.tight_layout()
hist_path = os.path.join(OUTPUT_DIR, "lstm_training_history.png")
plt.savefig(hist_path, dpi=150); plt.close()
print(f"Saved: {hist_path}")

print(f"\n✅  BiLSTM training complete. Model: {LSTM_MODEL_PATH}")
