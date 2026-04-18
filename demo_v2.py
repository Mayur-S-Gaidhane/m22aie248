"""
demo_v2.py
──────────
Unified Gradio demo showing:
  Tab 1 – CNN Model  (96%+ accuracy)
  Tab 2 – BiLSTM Model
  Tab 3 – Wav2Vec 2.0  (pretrained)
  Tab 4 – Model Comparison  (all 3 side by side)
  Tab 5 – Spectrogram Viewer
"""

import os
import numpy as np
import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
import gradio as gr
import soundfile as sf
import tempfile

from config import (
    MODEL_PATH, OUTPUT_DIR, EMOTIONS,
    SAMPLE_RATE, DURATION, N_MFCC, MAX_LEN
)

LSTM_MODEL_PATH = os.path.join(OUTPUT_DIR, "ser_lstm_model.h5")

# ── Emotion display ────────────────────────────────────────────────────────
EMOTION_EMOJI = {
    "neutral": "😐 Neutral",
    "happy":   "😄 Happy",
    "sad":     "😢 Sad",
    "angry":   "😠 Angry",
    "fearful": "😨 Fearful",
}

# ── Load CNN model ─────────────────────────────────────────────────────────
cnn_model = tf.keras.models.load_model(MODEL_PATH)
print("✅ CNN model loaded")

# ── Load LSTM model (if trained) ───────────────────────────────────────────
lstm_model = None
if os.path.exists(LSTM_MODEL_PATH):
    lstm_model = tf.keras.models.load_model(LSTM_MODEL_PATH)
    print("✅ LSTM model loaded")
else:
    print("⚠️  LSTM model not found. Run python train_lstm.py first.")

# ── Wav2Vec (lazy load) ────────────────────────────────────────────────────
wav2vec_predictor = None
def get_wav2vec():
    global wav2vec_predictor
    if wav2vec_predictor is None:
        try:
            from predict_wav2vec import get_wav2vec_predictor
            wav2vec_predictor = get_wav2vec_predictor()
        except Exception as e:
            print(f"Wav2Vec load error: {e}")
    return wav2vec_predictor


# ── Feature extraction ─────────────────────────────────────────────────────
def load_audio(audio):
    """Accept mic tuple or file path, return (signal, sr, tmp_path)."""
    if audio is None:
        return None, None, None
    if isinstance(audio, tuple):
        sr_in, waveform = audio
        if waveform.ndim > 1:
            waveform = waveform.mean(axis=1)
        waveform = waveform.astype(np.float32)
        if np.abs(waveform).max() > 1.0:
            waveform = waveform / 32768.0
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            tmp_path = f.name
        sf.write(tmp_path, waveform, sr_in)
        signal, sr = librosa.load(tmp_path, sr=SAMPLE_RATE, duration=DURATION)
        return signal, sr, tmp_path
    else:
        signal, sr = librosa.load(audio, sr=SAMPLE_RATE, duration=DURATION)
        return signal, sr, audio


def extract_cnn_features(signal, sr):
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
    return features[np.newaxis, ..., np.newaxis].astype(np.float32)  # (1,120,130,1)


def extract_lstm_features(signal, sr):
    cnn_feat = extract_cnn_features(signal, sr)        # (1,120,130,1)
    return cnn_feat[:, :, :, 0].transpose(0, 2, 1)    # (1,130,120)


# ── Prediction functions ───────────────────────────────────────────────────
def probs_to_output(probs):
    result = {EMOTION_EMOJI[em]: float(probs[i]) for i, em in enumerate(EMOTIONS)}
    top = EMOTIONS[int(np.argmax(probs))]
    summary = f"**{EMOTION_EMOJI[top]}**  —  Confidence: {np.max(probs)*100:.1f}%"
    return summary, result


def predict_cnn(audio):
    try:
        signal, sr, _ = load_audio(audio)
        if signal is None: return "⚠️ No audio.", {}
        features = extract_cnn_features(signal, sr)
        probs = cnn_model.predict(features, verbose=0)[0]
        return probs_to_output(probs)
    except Exception as e:
        return f"❌ {e}", {}


def predict_lstm(audio):
    if lstm_model is None:
        return "⚠️ LSTM model not trained yet. Run: python train_lstm.py", {}
    try:
        signal, sr, _ = load_audio(audio)
        if signal is None: return "⚠️ No audio.", {}
        features = extract_lstm_features(signal, sr)
        probs = lstm_model.predict(features, verbose=0)[0]
        return probs_to_output(probs)
    except Exception as e:
        return f"❌ {e}", {}


def predict_wav2vec_fn(audio):
    try:
        signal, sr, tmp_path = load_audio(audio)
        if signal is None: return "⚠️ No audio.", {}
        wv = get_wav2vec()
        if wv is None: return "⚠️ Wav2Vec model not available.", {}
        result_dict = wv.predict(tmp_path)
        probs = np.array([result_dict[e] for e in EMOTIONS])
        return probs_to_output(probs)
    except Exception as e:
        return f"❌ {e}", {}


def predict_all(audio):
    """Run all 3 models and return comparison."""
    try:
        signal, sr, tmp_path = load_audio(audio)
        if signal is None:
            return "⚠️ No audio.", {}, "⚠️", {}, "⚠️", {}

        # CNN
        cnn_feat  = extract_cnn_features(signal, sr)
        cnn_probs = cnn_model.predict(cnn_feat, verbose=0)[0]
        cnn_sum, cnn_res = probs_to_output(cnn_probs)

        # LSTM
        if lstm_model:
            lstm_feat  = extract_lstm_features(signal, sr)
            lstm_probs = lstm_model.predict(lstm_feat, verbose=0)[0]
            lstm_sum, lstm_res = probs_to_output(lstm_probs)
        else:
            lstm_sum = "⚠️ Run python train_lstm.py first"
            lstm_res = {}

        # Wav2Vec
        try:
            wv = get_wav2vec()
            if wv and tmp_path:
                rd = wv.predict(tmp_path)
                wv_probs = np.array([rd[e] for e in EMOTIONS])
                wv_sum, wv_res = probs_to_output(wv_probs)
            else:
                wv_sum, wv_res = "⚠️ Wav2Vec unavailable", {}
        except Exception as e:
            wv_sum, wv_res = f"⚠️ {e}", {}

        return cnn_sum, cnn_res, lstm_sum, lstm_res, wv_sum, wv_res
    except Exception as e:
        return f"❌ {e}", {}, "❌", {}, "❌", {}


def show_spectrogram(audio):
    """Show waveform + mel spectrogram + MFCC side by side."""
    try:
        signal, sr, _ = load_audio(audio)
        if signal is None:
            return None
        target_len = SAMPLE_RATE * DURATION
        if len(signal) < target_len:
            signal = np.pad(signal, (0, target_len - len(signal)))
        else:
            signal = signal[:target_len]

        fig, axes = plt.subplots(3, 1, figsize=(10, 9))
        fig.patch.set_facecolor('#1a1a2e')
        for ax in axes:
            ax.set_facecolor('#16213e')

        # Waveform
        times = np.linspace(0, DURATION, len(signal))
        axes[0].plot(times, signal, color='#4fc3f7', linewidth=0.8)
        axes[0].set_title("Waveform", color='white', fontsize=12)
        axes[0].set_xlabel("Time (s)", color='white')
        axes[0].tick_params(colors='white')
        for spine in axes[0].spines.values():
            spine.set_edgecolor('#333')

        # Mel Spectrogram
        mel_spec = librosa.feature.melspectrogram(y=signal, sr=sr, n_mels=128)
        mel_db   = librosa.power_to_db(mel_spec, ref=np.max)
        img1 = librosa.display.specshow(mel_db, sr=sr, x_axis='time',
                                         y_axis='mel', ax=axes[1], cmap='magma')
        axes[1].set_title("Mel Spectrogram", color='white', fontsize=12)
        axes[1].tick_params(colors='white')
        fig.colorbar(img1, ax=axes[1], format='%+2.0f dB')

        # MFCC
        mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=N_MFCC)
        img2 = librosa.display.specshow(mfcc, sr=sr, x_axis='time',
                                         ax=axes[2], cmap='coolwarm')
        axes[2].set_title("MFCC Features (40 coefficients)", color='white', fontsize=12)
        axes[2].tick_params(colors='white')
        fig.colorbar(img2, ax=axes[2])

        plt.suptitle("Audio Feature Visualization", color='white',
                     fontsize=14, fontweight='bold')
        plt.tight_layout()

        tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        plt.savefig(tmp.name, dpi=130, bbox_inches='tight',
                    facecolor=fig.get_facecolor())
        plt.close()
        return tmp.name
    except Exception as e:
        print(f"Spectrogram error: {e}")
        return None


# ── UI ─────────────────────────────────────────────────────────────────────
with gr.Blocks(title="SER – Model Comparison") as demo:

    gr.Markdown("""
    # 🎤 Speech Emotion Recognition — Multi-Model Demo
    ### CNN  ·  BiLSTM  ·  Wav2Vec 2.0
    **Team:** Raja Tyagi · Yashaswini Vadlamudi · Mayur Shriram Gaidhane  
    *Course: Speech Recognition*
    ---
    """)

    with gr.Tabs():

        # ── Tab 1: CNN ──────────────────────────────────────────────────────
        with gr.Tab("🧠 CNN Model"):
            gr.Markdown("### 2-D CNN on MFCC + Delta + Delta² Features  |  **96.47% Accuracy**")
            with gr.Row():
                with gr.Column():
                    mic1  = gr.Audio(sources=["microphone"], type="numpy", label="Record")
                    btn1m = gr.Button("Analyze", variant="primary")
                    file1  = gr.Audio(sources=["upload"], type="filepath", label="Upload")
                    btn1f  = gr.Button("Analyze File", variant="secondary")
                with gr.Column():
                    sum1 = gr.Markdown()
                    lbl1 = gr.Label(num_top_classes=5, label="CNN Predictions")
            btn1m.click(predict_cnn, inputs=[mic1],  outputs=[sum1, lbl1])
            btn1f.click(predict_cnn, inputs=[file1], outputs=[sum1, lbl1])

        # ── Tab 2: BiLSTM ────────────────────────────────────────────────────
        with gr.Tab("🔁 BiLSTM Model"):
            gr.Markdown("### Bidirectional LSTM — Captures Temporal Patterns in Speech")
            with gr.Row():
                with gr.Column():
                    mic2  = gr.Audio(sources=["microphone"], type="numpy", label="Record")
                    btn2m = gr.Button("Analyze", variant="primary")
                    file2  = gr.Audio(sources=["upload"], type="filepath", label="Upload")
                    btn2f  = gr.Button("Analyze File", variant="secondary")
                with gr.Column():
                    sum2 = gr.Markdown()
                    lbl2 = gr.Label(num_top_classes=5, label="BiLSTM Predictions")
            btn2m.click(predict_lstm, inputs=[mic2],  outputs=[sum2, lbl2])
            btn2f.click(predict_lstm, inputs=[file2], outputs=[sum2, lbl2])

        # ── Tab 3: Wav2Vec ───────────────────────────────────────────────────
        with gr.Tab("🌊 Wav2Vec 2.0"):
            gr.Markdown("### Wav2Vec 2.0 — Self-Supervised Pretrained on 960h of Speech")
            with gr.Row():
                with gr.Column():
                    mic3  = gr.Audio(sources=["microphone"], type="numpy", label="Record")
                    btn3m = gr.Button("Analyze", variant="primary")
                    file3  = gr.Audio(sources=["upload"], type="filepath", label="Upload")
                    btn3f  = gr.Button("Analyze File", variant="secondary")
                with gr.Column():
                    sum3 = gr.Markdown()
                    lbl3 = gr.Label(num_top_classes=5, label="Wav2Vec Predictions")
            btn3m.click(predict_wav2vec_fn, inputs=[mic3],  outputs=[sum3, lbl3])
            btn3f.click(predict_wav2vec_fn, inputs=[file3], outputs=[sum3, lbl3])

        # ── Tab 4: Comparison ────────────────────────────────────────────────
        with gr.Tab("⚖️ Model Comparison"):
            gr.Markdown("### Compare All 3 Models on the Same Audio")
            with gr.Row():
                mic4  = gr.Audio(sources=["microphone"], type="numpy", label="Record")
                file4 = gr.Audio(sources=["upload"], type="filepath", label="Upload")
            with gr.Row():
                btn4m = gr.Button("🎙️ Compare Recording", variant="primary", scale=1)
                btn4f = gr.Button("📂 Compare File",      variant="secondary", scale=1)
            with gr.Row():
                with gr.Column():
                    gr.Markdown("#### 🧠 CNN")
                    sum4a = gr.Markdown()
                    lbl4a = gr.Label(num_top_classes=5, label="CNN")
                with gr.Column():
                    gr.Markdown("#### 🔁 BiLSTM")
                    sum4b = gr.Markdown()
                    lbl4b = gr.Label(num_top_classes=5, label="BiLSTM")
                with gr.Column():
                    gr.Markdown("#### 🌊 Wav2Vec 2.0")
                    sum4c = gr.Markdown()
                    lbl4c = gr.Label(num_top_classes=5, label="Wav2Vec")
            btn4m.click(predict_all, inputs=[mic4],  outputs=[sum4a,lbl4a,sum4b,lbl4b,sum4c,lbl4c])
            btn4f.click(predict_all, inputs=[file4], outputs=[sum4a,lbl4a,sum4b,lbl4b,sum4c,lbl4c])

        # ── Tab 5: Spectrogram ───────────────────────────────────────────────
        with gr.Tab("📊 Feature Visualizer"):
            gr.Markdown("### Waveform · Mel Spectrogram · MFCC Visualization")
            with gr.Row():
                mic5  = gr.Audio(sources=["microphone"], type="numpy", label="Record")
                file5 = gr.Audio(sources=["upload"], type="filepath", label="Upload")
            with gr.Row():
                btn5m = gr.Button("🎙️ Visualize Recording", variant="primary")
                btn5f = gr.Button("📂 Visualize File",      variant="secondary")
            spec_img = gr.Image(label="Feature Visualization", type="filepath")
            btn5m.click(show_spectrogram, inputs=[mic5],  outputs=[spec_img])
            btn5f.click(show_spectrogram, inputs=[file5], outputs=[spec_img])

    gr.Markdown("""
    ---
    | Model | Architecture | Key Strength |
    |---|---|---|
    | **CNN** | 4-block 2-D CNN | Spatial patterns in MFCC |
    | **BiLSTM** | 3-layer Bidirectional LSTM | Temporal dynamics of speech |
    | **Wav2Vec 2.0** | Transformer + self-supervised | Real-world speech generalization |
    """)

if __name__ == "__main__":
    demo.launch(share=False, inbrowser=True, theme=gr.themes.Soft())
