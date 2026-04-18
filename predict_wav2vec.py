"""
predict_wav2vec.py  (v3 - matches fast fine-tuning strategy)
─────────────────────────────────────────────────────────────
Uses fine-tuned classifier on top of frozen Wav2Vec2 embeddings.
Falls back to pretrained model if fine-tuning not done yet.
"""

import os
import numpy as np
import librosa
import torch
import torch.nn as nn
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

from config import DURATION, OUTPUT_DIR, EMOTIONS

FINETUNED_PATH = os.path.join(OUTPUT_DIR, "wav2vec_finetuned")
BEST_MODEL_PT  = os.path.join(FINETUNED_PATH, "best_model.pt")
NORM_STATS     = os.path.join(FINETUNED_PATH, "norm_stats.npz")
WAV2VEC_BASE   = "facebook/wav2vec2-base"
HF_MODEL       = "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"
SR             = 16000

LABEL_MAP = {
    "angry": "angry", "calm": "neutral", "disgust": "angry",
    "fearful": "fearful", "happy": "happy",
    "neutral": "neutral", "sad": "sad", "surprised": "happy",
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class EmotionClassifier(nn.Module):
    def __init__(self, input_dim=768, num_classes=len(EMOTIONS)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512), nn.BatchNorm1d(512),
            nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.BatchNorm1d(256),
            nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
    def forward(self, x):
        return self.net(x)


class FinetunedWav2VecPredictor:
    def __init__(self):
        print("Loading fine-tuned Wav2Vec2 predictor...")
        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
            FINETUNED_PATH
        )
        self.wav2vec = Wav2Vec2Model.from_pretrained(WAV2VEC_BASE).to(device)
        self.wav2vec.eval()
        for p in self.wav2vec.parameters():
            p.requires_grad = False

        self.classifier = EmotionClassifier().to(device)
        self.classifier.load_state_dict(
            torch.load(BEST_MODEL_PT, map_location=device, weights_only=True)
        )
        self.classifier.eval()

        stats      = np.load(NORM_STATS)
        self.mean  = stats["mean"]
        self.std   = stats["std"]
        print("✅ Fine-tuned Wav2Vec2 loaded!")

    def predict(self, audio_path: str) -> dict:
        signal, _ = librosa.load(audio_path, sr=SR, duration=DURATION)
        target_len = SR * DURATION
        if len(signal) < target_len:
            signal = np.pad(signal, (0, target_len - len(signal)))
        else:
            signal = signal[:target_len]

        inputs = self.feature_extractor(
            signal, sampling_rate=SR,
            return_tensors="pt", padding=True
        )
        with torch.no_grad():
            emb    = self.wav2vec(inputs.input_values.to(device))
            emb    = emb.last_hidden_state.mean(dim=1).cpu().numpy()
            emb    = (emb - self.mean) / self.std
            logits = self.classifier(torch.FloatTensor(emb).to(device))
            probs  = torch.softmax(logits, dim=-1).cpu().numpy()[0]

        return {EMOTIONS[i]: float(probs[i]) for i in range(len(EMOTIONS))}


class PretrainedWav2VecPredictor:
    def __init__(self):
        print("Loading pretrained Wav2Vec2 model...")
        from transformers import (AutoFeatureExtractor,
                                   AutoModelForAudioClassification)
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(HF_MODEL)
        self.model = AutoModelForAudioClassification.from_pretrained(HF_MODEL)
        self.model.eval()
        self.id2label = self.model.config.id2label
        print("✅ Pretrained Wav2Vec2 loaded!")

    def predict(self, audio_path: str) -> dict:
        signal, _ = librosa.load(audio_path, sr=SR, duration=DURATION)
        target_len = SR * DURATION
        if len(signal) < target_len:
            signal = np.pad(signal, (0, target_len - len(signal)))
        else:
            signal = signal[:target_len]

        inputs = self.feature_extractor(
            signal, sampling_rate=SR,
            return_tensors="pt", padding=True
        )
        with torch.no_grad():
            logits = self.model(**inputs).logits
        probs  = torch.softmax(logits, dim=-1).squeeze().numpy()
        result = {e: 0.0 for e in EMOTIONS}
        for idx, prob in enumerate(probs):
            our_label = LABEL_MAP.get(self.id2label[idx].lower(), "neutral")
            result[our_label] += float(prob)
        total = sum(result.values())
        return {k: v/total for k, v in result.items()}


_predictor = None

def get_wav2vec_predictor():
    global _predictor
    if _predictor is None:
        if os.path.exists(BEST_MODEL_PT) and os.path.exists(NORM_STATS):
            _predictor = FinetunedWav2VecPredictor()
        else:
            _predictor = PretrainedWav2VecPredictor()
    return _predictor

def is_finetuned():
    return os.path.exists(BEST_MODEL_PT) and os.path.exists(NORM_STATS)


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python predict_wav2vec.py <audio.wav>")
        sys.exit(1)
    pred   = get_wav2vec_predictor()
    result = pred.predict(sys.argv[1])
    status = "Fine-tuned" if is_finetuned() else "Pretrained"
    print(f"\nWav2Vec ({status}) Predictions:")
    for k, v in sorted(result.items(), key=lambda x: -x[1]):
        print(f"  {k:10s}: {v*100:.1f}%")
