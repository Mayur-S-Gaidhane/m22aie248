import os, glob
import numpy as np
import librosa
from tqdm import tqdm
from config import DATA_DIR, EMOTION_MAP, EMOTIONS, SAMPLE_RATE, DURATION, N_MFCC, MAX_LEN

def extract_features(signal, sr):
    target_len = SAMPLE_RATE * DURATION
    if len(signal) < target_len:
        signal = np.pad(signal, (0, target_len - len(signal)))
    else:
        signal = signal[:target_len]
    mfcc   = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=N_MFCC)
    delta  = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)
    features = np.vstack([mfcc, delta, delta2])
    if features.shape[1] < MAX_LEN:
        features = np.pad(features, ((0,0),(0, MAX_LEN - features.shape[1])))
    else:
        features = features[:, :MAX_LEN]
    return features  # (120, 130)

def augment_signal(signal, sr):
    augmented = [signal]
    augmented.append(signal + 0.005 * np.random.randn(len(signal)))
    augmented.append(librosa.effects.pitch_shift(signal, sr=sr, n_steps=2))
    augmented.append(librosa.effects.pitch_shift(signal, sr=sr, n_steps=-2))
    augmented.append(librosa.effects.time_stretch(signal, rate=0.9))
    return augmented

def label_from_filename(filename):
    parts = os.path.basename(filename).replace(".wav","").split("-")
    if len(parts) < 3:
        return None
    return EMOTION_MAP.get(parts[2], None)

def load_ravdess(data_dir=DATA_DIR, augment=True):
    wav_files = sorted(glob.glob(os.path.join(data_dir,"**","*.wav"), recursive=True))
    if not wav_files:
        raise FileNotFoundError(f"No .wav files found under: {data_dir}")
    print(f"Found {len(wav_files)} .wav files.")
    X, y = [], []
    label2idx = {e:i for i,e in enumerate(EMOTIONS)}
    for fp in tqdm(wav_files, desc="Extracting features"):
        label = label_from_filename(fp)
        if label is None:
            continue
        try:
            signal, sr = librosa.load(fp, sr=SAMPLE_RATE, duration=DURATION)
        except:
            continue
        signals = augment_signal(signal, sr) if augment else [signal]
        for sig in signals:
            feat = extract_features(sig, sr)
            X.append(feat)
            y.append(label2idx[label])
    X = np.array(X, dtype=np.float32)[..., np.newaxis]
    y = np.array(y, dtype=np.int32)
    print(f"Dataset shape: X={X.shape}, y={y.shape}")
    from collections import Counter
    print("Class distribution:", dict(Counter(EMOTIONS[i] for i in y)))
    return X, y
