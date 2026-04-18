import os
import numpy as np
import librosa
import tensorflow as tf
import gradio as gr
import soundfile as sf
import tempfile

from config import MODEL_PATH, EMOTIONS, SAMPLE_RATE, DURATION, N_MFCC, MAX_LEN

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run python train.py first.")

model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded:", MODEL_PATH)

EMOTION_EMOJI = {
    "neutral":  "😐 Neutral",
    "happy":    "😄 Happy",
    "sad":      "😢 Sad",
    "angry":    "😠 Angry",
    "fearful":  "😨 Fearful",
}

def extract_features(signal, sr):
    """Same as training: MFCC + Delta + Delta2 → (120, 130)"""
    target_len = SAMPLE_RATE * DURATION
    if len(signal) < target_len:
        signal = np.pad(signal, (0, target_len - len(signal)))
    else:
        signal = signal[:target_len]

    mfcc   = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=N_MFCC)
    delta  = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)
    features = np.vstack([mfcc, delta, delta2])   # (120, T)

    if features.shape[1] < MAX_LEN:
        features = np.pad(features, ((0,0),(0, MAX_LEN - features.shape[1])))
    else:
        features = features[:, :MAX_LEN]

    return features[np.newaxis, ..., np.newaxis].astype(np.float32)  # (1,120,130,1)

def predict_emotion(audio):
    try:
        if audio is None:
            return "⚠️ No audio received. Please record or upload.", {}

        if isinstance(audio, tuple):
            sr_in, waveform = audio
            if waveform.ndim > 1:
                waveform = waveform.mean(axis=1)  # stereo → mono
            waveform = waveform.astype(np.float32)
            if waveform.max() > 1.0:
                waveform = waveform / 32768.0     # int16 → float
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                tmp_path = f.name
            sf.write(tmp_path, waveform, sr_in)
            audio_path = tmp_path
        else:
            audio_path = audio

        signal, sr = librosa.load(audio_path, sr=SAMPLE_RATE, duration=DURATION)
        features = extract_features(signal, sr)
        probs = model.predict(features, verbose=0)[0]

        result = {EMOTION_EMOJI[em]: float(probs[i]) for i, em in enumerate(EMOTIONS)}
        top_emotion = EMOTIONS[int(np.argmax(probs))]
        summary = f"**Detected Emotion: {EMOTION_EMOJI[top_emotion]}**\n\nConfidence: {np.max(probs)*100:.1f}%"
        return summary, result

    except Exception as e:
        return f"❌ Error: {str(e)}", {}

with gr.Blocks(title="Speech Emotion Recognition") as demo:
    gr.Markdown("""
    # 🎤 Speech Emotion Recognition
    ### Deep Learning CNN · RAVDESS · MFCC + Delta Features · 96.47% Accuracy
    **Team:** Raja Tyagi · Yashaswini Vadlamudi · Mayur Shriram Gaidhane  
    *Course: Speech Recognition*
    ---
    """)

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 🎙️ Record Your Voice")
            mic_input  = gr.Audio(sources=["microphone"], type="numpy", label="Speak here…")
            mic_button = gr.Button("Analyze Recording", variant="primary")

            gr.Markdown("---\n### 📂 Or Upload a .wav File")
            file_input  = gr.Audio(sources=["upload"], type="filepath", label="Upload audio")
            file_button = gr.Button("Analyze File", variant="secondary")

        with gr.Column(scale=1):
            gr.Markdown("### 📊 Results")
            summary_out = gr.Markdown()
            label_out   = gr.Label(num_top_classes=5, label="Emotion Probabilities")

    gr.Markdown("""
    ---
    **How it works:**  
    1. Audio → MFCC + Delta + Delta-Delta features (120 × 130)  
    2. 4-block 2-D CNN classifies the feature map  
    3. Softmax outputs probability for each emotion  
    **Emotions:** Neutral · Happy · Sad · Angry · Fearful
    """)

    mic_button.click(predict_emotion,  inputs=[mic_input],  outputs=[summary_out, label_out])
    file_button.click(predict_emotion, inputs=[file_input], outputs=[summary_out, label_out])

if __name__ == "__main__":
    demo.launch(share=False, inbrowser=True, theme=gr.themes.Soft())
