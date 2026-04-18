"""
finetune_wav2vec.py  (v2 - fast strategy)
─────────────────────────────────────────
Strategy: Extract wav2vec embeddings ONCE → save to disk → train classifier only.

Phase 1: Feature extraction  (~10-15 min, runs once)
Phase 2: Classifier training (~3-5 min, very fast)

Total: ~20 min vs 7+ hours before
"""

import os, glob
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, TensorDataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

from config import DATA_DIR, OUTPUT_DIR, EMOTIONS, EMOTION_MAP

# ── Settings ───────────────────────────────────────────────────────────────
WAV2VEC_BASE   = "facebook/wav2vec2-base"
FINETUNED_PATH = os.path.join(OUTPUT_DIR, "wav2vec_finetuned")
EMBEDDINGS_PATH= os.path.join(OUTPUT_DIR, "wav2vec_embeddings.npz")
BEST_MODEL_PT  = os.path.join(FINETUNED_PATH, "best_model.pt")
SR             = 16000
DURATION       = 3
BATCH_SIZE     = 64     # large batch — classifier only, very fast
EPOCHS         = 30
LR             = 1e-3
RANDOM_STATE   = 42
TEST_SIZE      = 0.20

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
os.makedirs(FINETUNED_PATH, exist_ok=True)

LABEL_MAP = {e: i for i, e in enumerate(EMOTIONS)}


# ── Phase 1: Extract wav2vec embeddings ────────────────────────────────────
def extract_embeddings():
    """
    Run Wav2Vec2 over all RAVDESS files ONCE and save embeddings.
    Only needs to run once — cached to disk afterwards.
    """
    if os.path.exists(EMBEDDINGS_PATH):
        print(f"Found cached embeddings at {EMBEDDINGS_PATH} — skipping extraction.")
        data = np.load(EMBEDDINGS_PATH)
        return data["X"], data["y"]

    print("\n=== Phase 1: Extracting Wav2Vec2 embeddings (runs once) ===")
    wav_files = sorted(glob.glob(
        os.path.join(DATA_DIR, "**", "*.wav"), recursive=True
    ))

    paths, labels = [], []
    for fp in wav_files:
        parts = os.path.basename(fp).replace(".wav","").split("-")
        if len(parts) < 3: continue
        label = EMOTION_MAP.get(parts[2], None)
        if label is None: continue
        paths.append(fp)
        labels.append(LABEL_MAP[label])
    print(f"Found {len(paths)} files.")

    # Load wav2vec feature extractor + model (frozen)
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(WAV2VEC_BASE)
    wav2vec = Wav2Vec2Model.from_pretrained(WAV2VEC_BASE).to(device)
    wav2vec.eval()
    for p in wav2vec.parameters():
        p.requires_grad = False

    embeddings, y_list = [], []
    for fp, label in tqdm(zip(paths, labels),
                          total=len(paths), desc="Extracting embeddings"):
        try:
            signal, _ = librosa.load(fp, sr=SR, duration=DURATION)
            target_len = SR * DURATION
            if len(signal) < target_len:
                signal = np.pad(signal, (0, target_len - len(signal)))
            else:
                signal = signal[:target_len]

            inputs = feature_extractor(
                signal, sampling_rate=SR,
                return_tensors="pt", padding=True
            )
            input_values = inputs.input_values.to(device)

            with torch.no_grad():
                outputs = wav2vec(input_values)
                # Mean pool over time → (1, 768)
                emb = outputs.last_hidden_state.mean(dim=1).cpu().numpy()

            embeddings.append(emb[0])
            y_list.append(label)
        except Exception as e:
            print(f"  Skipping {fp}: {e}")

    X = np.array(embeddings, dtype=np.float32)   # (N, 768)
    y = np.array(y_list,     dtype=np.int32)

    np.savez(EMBEDDINGS_PATH, X=X, y=y)
    print(f"Saved embeddings: {X.shape} → {EMBEDDINGS_PATH}")
    return X, y


# ── Phase 2: Train lightweight classifier ─────────────────────────────────
class EmotionClassifier(nn.Module):
    def __init__(self, input_dim=768, num_classes=len(EMOTIONS)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.net(x)


def train_classifier(X, y):
    print("\n=== Phase 2: Training emotion classifier ===")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.10,
        stratify=y_train, random_state=RANDOM_STATE
    )
    print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    # Normalize embeddings
    mean = X_train.mean(axis=0)
    std  = X_train.std(axis=0) + 1e-8
    X_train = (X_train - mean) / std
    X_val   = (X_val   - mean) / std
    X_test  = (X_test  - mean) / std

    # Save normalization stats for inference
    np.savez(os.path.join(FINETUNED_PATH, "norm_stats.npz"), mean=mean, std=std)

    def to_loader(X_, y_, shuffle=True):
        ds = TensorDataset(torch.FloatTensor(X_), torch.LongTensor(y_))
        return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)

    train_loader = to_loader(X_train, y_train, shuffle=True)
    val_loader   = to_loader(X_val,   y_val,   shuffle=False)
    test_loader  = to_loader(X_test,  y_test,  shuffle=False)

    model     = EmotionClassifier().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    best_val_acc     = 0.0
    patience_counter = 0
    history = {"train_acc": [], "val_acc": [], "train_loss": [], "val_loss": []}

    for epoch in range(1, EPOCHS + 1):
        # Train
        model.train()
        t_loss, t_correct, t_total = 0, 0, 0
        for Xb, yb in train_loader:
            Xb, yb = Xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(Xb)
            loss   = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            t_loss    += loss.item() * len(yb)
            t_correct += (logits.argmax(1) == yb).sum().item()
            t_total   += len(yb)

        # Validate
        model.eval()
        v_loss, v_correct, v_total = 0, 0, 0
        with torch.no_grad():
            for Xb, yb in val_loader:
                Xb, yb = Xb.to(device), yb.to(device)
                logits  = model(Xb)
                loss    = criterion(logits, yb)
                v_loss    += loss.item() * len(yb)
                v_correct += (logits.argmax(1) == yb).sum().item()
                v_total   += len(yb)

        t_acc = t_correct / t_total
        v_acc = v_correct / v_total
        history["train_acc"].append(t_acc)
        history["val_acc"].append(v_acc)
        history["train_loss"].append(t_loss / t_total)
        history["val_loss"].append(v_loss / v_total)

        print(f"Epoch {epoch:3d} | Train: {t_acc*100:.2f}% | "
              f"Val: {v_acc*100:.2f}% | Loss: {v_loss/v_total:.4f}")

        scheduler.step(v_acc)

        if v_acc > best_val_acc:
            best_val_acc = v_acc
            torch.save(model.state_dict(), BEST_MODEL_PT)
            print(f"  ✅ Saved (val={best_val_acc*100:.2f}%)")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= 7:
                print("Early stopping."); break

    # ── Test ───────────────────────────────────────────────────────────────
    model.load_state_dict(torch.load(BEST_MODEL_PT, map_location=device,
                                      weights_only=True))
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for Xb, yb in test_loader:
            logits = model(Xb.to(device))
            all_preds.extend(logits.argmax(1).cpu().numpy())
            all_labels.extend(yb.numpy())

    acc = accuracy_score(all_labels, all_preds)
    print(f"\n✅  Wav2Vec Fine-tuned Test Accuracy: {acc*100:.2f}%\n")
    print(classification_report(all_labels, all_preds, target_names=EMOTIONS))

    # Plots
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=EMOTIONS, yticklabels=EMOTIONS)
    plt.title(f"Wav2Vec Fine-tuned  (Acc: {acc*100:.1f}%)")
    plt.ylabel("True"); plt.xlabel("Predicted"); plt.tight_layout()
    cm_path = os.path.join(OUTPUT_DIR, "wav2vec_finetuned_confusion_matrix.png")
    plt.savefig(cm_path, dpi=150); plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot([a*100 for a in history["train_acc"]], label="Train")
    axes[0].plot([a*100 for a in history["val_acc"]],   label="Val")
    axes[0].set_title("Wav2Vec Classifier Accuracy")
    axes[0].set_ylabel("Accuracy %"); axes[0].legend(); axes[0].grid(True, alpha=0.3)
    axes[1].plot(history["train_loss"], label="Train")
    axes[1].plot(history["val_loss"],   label="Val")
    axes[1].set_title("Wav2Vec Classifier Loss")
    axes[1].legend(); axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "wav2vec_finetuned_history.png"), dpi=150)
    plt.close()

    # Save feature extractor for inference
    Wav2Vec2FeatureExtractor.from_pretrained(WAV2VEC_BASE).save_pretrained(
        FINETUNED_PATH
    )
    print(f"✅  Done! Model: {BEST_MODEL_PT}")
    print(f"    Confusion matrix saved to outputs/")
    return acc


if __name__ == "__main__":
    X, y = extract_embeddings()
    train_classifier(X, y)
