"""
train.py
────────
Full training pipeline:
  1. Load & split data
  2. Build CNN
  3. Train with early-stopping + LR reduction
  4. Save model + training curves
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report,
                              confusion_matrix, accuracy_score)
import tensorflow as tf

from config import (
    MODEL_PATH, OUTPUT_DIR, EMOTIONS, NUM_CLASSES,
    TEST_SIZE, VAL_SIZE, BATCH_SIZE, EPOCHS, RANDOM_STATE
)
from data_loader import load_ravdess
from model import build_cnn


# ── reproducibility ───────────────────────────────────────────────────────
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)


# ── 1. Load data ──────────────────────────────────────────────────────────
print("\n=== Loading RAVDESS dataset ===")
X, y = load_ravdess()

# Train / val / test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
)
# carve out validation from training set
val_fraction = VAL_SIZE / (1 - TEST_SIZE)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train,
    test_size=val_fraction, stratify=y_train, random_state=RANDOM_STATE
)

print(f"Train: {len(X_train)}  |  Val: {len(X_val)}  |  Test: {len(X_test)}")


# ── 2. Build model ────────────────────────────────────────────────────────
print("\n=== Building CNN model ===")
model = build_cnn()
model.summary()


# ── 3. Callbacks ──────────────────────────────────────────────────────────
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        MODEL_PATH, monitor="val_accuracy",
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
print("\n=== Training ===")
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    verbose=1,
)


# ── 5. Evaluate on test set ────────────────────────────────────────────────
print("\n=== Evaluation on Test Set ===")
y_pred_prob = model.predict(X_test, verbose=0)
y_pred      = np.argmax(y_pred_prob, axis=1)

acc = accuracy_score(y_test, y_pred)
print(f"\n✅  Test Accuracy: {acc * 100:.2f}%\n")
print(classification_report(y_test, y_pred, target_names=EMOTIONS))


# ── 6. Confusion matrix plot ───────────────────────────────────────────────
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=EMOTIONS, yticklabels=EMOTIONS,
            linewidths=0.5)
plt.title(f"Confusion Matrix  (Test Acc: {acc*100:.1f}%)", fontsize=14)
plt.ylabel("True Label"); plt.xlabel("Predicted Label")
plt.tight_layout()
cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
plt.savefig(cm_path, dpi=150)
print(f"Saved: {cm_path}")
plt.close()


# ── 7. Training curves plot ────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(history.history["accuracy"],   label="Train")
axes[0].plot(history.history["val_accuracy"], label="Val")
axes[0].set_title("Accuracy"); axes[0].set_xlabel("Epoch")
axes[0].legend(); axes[0].grid(True, alpha=0.3)

axes[1].plot(history.history["loss"],     label="Train")
axes[1].plot(history.history["val_loss"], label="Val")
axes[1].set_title("Loss"); axes[1].set_xlabel("Epoch")
axes[1].legend(); axes[1].grid(True, alpha=0.3)

fig.suptitle("CNN Training History – Speech Emotion Recognition", fontsize=13)
plt.tight_layout()
hist_path = os.path.join(OUTPUT_DIR, "training_history.png")
plt.savefig(hist_path, dpi=150)
print(f"Saved: {hist_path}")
plt.close()


print("\n✅  Training complete.  Model saved to:", MODEL_PATH)
print("   Plots saved to:       ", OUTPUT_DIR)
