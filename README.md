# Speech Emotion Recognition (SER) from Audio using Deep Learning

**Course:** Speech Recognition / Speech Understanding  
**Team Members:** Raja Tyagi · Yashaswini Vadlamudi · Mayur Shriram Gaidhane  
**Roll Numbers:** M24EEV508 · M24EEV515 · M22AIE248  

---

> ⚠️ **Important for anyone cloning this repo:**
> The RAVDESS dataset (1.2 GB) is NOT included in this repository.
> You must download it before running any code.
> See [Dataset Setup](#dataset-setup) section below for instructions.
> Quick command: `kaggle datasets download -d uwrfkaggler/ravdess-emotional-speech-audio -p data/RAVDESS --unzip`



## Table of Contents

1. [Project Overview](#project-overview)
2. [System Requirements](#system-requirements)
3. [Project Structure](#project-structure)
4. [Installation](#installation)
5. [Dataset Setup](#dataset-setup)
6. [Running the Project](#running-the-project)
7. [Model Architectures](#model-architectures)
8. [Results](#results)
9. [Demo Usage](#demo-usage)
10. [File Descriptions](#file-descriptions)
11. [Troubleshooting](#troubleshooting)
12. [References](#references)

---

## Project Overview

This project implements a complete Speech Emotion Recognition (SER) system that identifies human emotions from speech audio signals. The system implements and compares three deep learning architectures:

- **CNN** — 2D Convolutional Neural Network on MFCC feature maps
- **BiLSTM** — Bidirectional LSTM for temporal sequence modeling
- **Wav2Vec 2.0** — Self-supervised transformer fine-tuned on RAVDESS

### Emotions Recognized
`Neutral` · `Happy` · `Sad` · `Angry` · `Fearful`

### Key Results

| Model | Test Accuracy | Parameters |
|---|---|---|
| CNN | 96.47% | 455K |
| BiLSTM | 96.76% | ~2.1M |
| Wav2Vec 2.0 (fine-tuned) | 92.20% | 94M (frozen) + 200K (classifier) |

---

## System Requirements

### Minimum (CPU only)
- OS: Windows 10/11 with WSL2 Ubuntu, or Linux, or macOS
- RAM: 8 GB
- Storage: 5 GB free space
- Python: 3.10 (strongly recommended)

### Recommended (with GPU)
- NVIDIA GPU with CUDA 12.1+ support
- GPU VRAM: 2 GB minimum
- RAM: 16 GB

### Software Prerequisites
- [Miniconda](https://docs.conda.io/en/latest/miniconda.html) or Anaconda
- Git (optional)
- Kaggle account (free) for dataset download

---

## Project Structure

```
ser_project/
│
├── config.py                   # All settings — paths, hyperparameters
├── data_loader.py              # RAVDESS loader + MFCC feature extraction + augmentation
├── model.py                    # CNN architecture (4-block 2D CNN)
├── model_lstm.py               # BiLSTM architecture (3-layer bidirectional)
├── train.py                    # CNN training pipeline
├── train_lstm.py               # BiLSTM training pipeline
├── finetune_wav2vec.py         # Wav2Vec2 fine-tuning (2-phase: extract + train)
├── predict_wav2vec.py          # Wav2Vec2 inference wrapper
├── demo_v2.py                  # Unified 5-tab Gradio demo (USE THIS FOR DEMO)
├── demo.py                     # Simple single-model demo (CNN only)
│
├── requirements.txt            # All Python dependencies
│
├── data/
│   └── RAVDESS/                # Dataset goes here (created after download)
│       ├── Actor_01/
│       ├── Actor_02/
│       └── ... (Actor_01 to Actor_24)
│
└── outputs/                    # All model files and plots saved here
    ├── ser_cnn_model.h5                        # Trained CNN model
    ├── ser_lstm_model.h5                       # Trained BiLSTM model
    ├── wav2vec_finetuned/
    │   ├── best_model.pt                       # Fine-tuned Wav2Vec classifier
    │   ├── norm_stats.npz                      # Normalization statistics
    │   └── preprocessor_config.json            # Feature extractor config
    ├── wav2vec_embeddings.npz                  # Cached Wav2Vec embeddings
    ├── confusion_matrix.png                    # CNN confusion matrix
    ├── training_history.png                    # CNN training curves
    ├── lstm_confusion_matrix.png               # BiLSTM confusion matrix
    ├── lstm_training_history.png               # BiLSTM training curves
    └── wav2vec_finetuned_confusion_matrix.png  # Wav2Vec confusion matrix
```

---

## Installation

### Step 1 — Create Conda environment with Python 3.10

```bash
conda create -n ser_env python=3.10 -y
conda activate ser_env
```

### Step 2 — Install system audio libraries (WSL/Linux)

```bash
sudo apt-get update -qq
sudo apt-get install -y ffmpeg libsndfile1
```

> On macOS: `brew install ffmpeg`  
> On Windows native: install ffmpeg from https://ffmpeg.org/download.html

### Step 3 — Install Python packages

**Option A — CPU only (works on all machines):**
```bash
pip install -r requirements.txt
```

**Option B — GPU support (NVIDIA GPU required):**
```bash
# Install everything except torch first
pip install librosa soundfile numpy pandas matplotlib seaborn scikit-learn tensorflow gradio kaggle tqdm transformers huggingface-hub soundfile

# Then install GPU PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

### Step 4 — Verify GPU (optional)

```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
```

---

## Dataset Setup

### Option A — Automatic download via Kaggle API (recommended)

**1. Get Kaggle API key:**
- Go to https://www.kaggle.com/settings
- Scroll to "API" section → click "Create New Token"
- Copy the JSON shown

**2. Save credentials:**
```bash
mkdir -p ~/.kaggle
nano ~/.kaggle/kaggle.json
# Paste: {"username":"YOUR_USERNAME","key":"YOUR_API_KEY"}
# Save: Ctrl+X → Y → Enter
chmod 600 ~/.kaggle/kaggle.json
```

**3. Download dataset:**
```bash
mkdir -p data/RAVDESS
kaggle datasets download -d uwrfkaggler/ravdess-emotional-speech-audio \
      -p data/RAVDESS --unzip
```

### Option B — Manual download

1. Go to: https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio
2. Click Download (requires free Kaggle account)
3. Unzip contents into `data/RAVDESS/`
4. Verify structure:
```bash
ls data/RAVDESS/
# Should show: Actor_01  Actor_02  ...  Actor_24
```

### RAVDESS Filename Format

```
03-01-{emotion}-{intensity}-{statement}-{repetition}-{actor}.wav
                  ↑
         01=neutral, 03=happy, 04=sad, 05=angry, 06=fearful
```

---

## Running the Project

### Quick Start — Train all models then launch demo

> ✅ **Pre-trained models are included** in `outputs/` folder.
> You can skip training and directly run `python demo_v2.py` to launch the demo.
> To retrain from scratch, follow the Running the Project section.

```bash
conda activate ser_env
cd ser_project/

# Step 1: Train CNN (~30-45 min on CPU, ~5 min on GPU)
python train.py

# Step 2: Train BiLSTM (~30-45 min on CPU, ~8 min on GPU)
python train_lstm.py

# Step 3: Fine-tune Wav2Vec (~20 min on CPU/GPU)
python finetune_wav2vec.py

# Step 4: Launch demo
python demo_v2.py
```

---

### Detailed Run Instructions

#### Train CNN Model

```bash
python train.py
```

**What it does:**
- Loads RAVDESS dataset (1728 matched files)
- Applies 5x data augmentation → 8640 samples
- Extracts MFCC + Delta + Delta² features (120 × 130 feature map)
- Trains 4-block 2D CNN with BatchNorm, Dropout, L2 regularization
- Early stopping + learning rate reduction on plateau
- Saves best model to `outputs/ser_cnn_model.h5`
- Saves confusion matrix and training curves to `outputs/`

**Expected output:**
```
=== Loading RAVDESS dataset ===
Found 2880 .wav files.
Dataset shape: X=(8640, 120, 130, 1)
...
✅  Test Accuracy: 96.47%
```

**Time:** ~30-45 min CPU / ~5 min GPU

---

#### Train BiLSTM Model

```bash
python train_lstm.py
```

**What it does:**
- Reuses same features as CNN (runs data_loader again)
- Transposes features to (130, 120) for sequence input
- Trains 3-layer Bidirectional LSTM
- Saves best model to `outputs/ser_lstm_model.h5`

**Expected output:**
```
✅  LSTM Test Accuracy: 96.76%
```

**Time:** ~30-45 min CPU / ~8 min GPU

> **Tip:** Run CNN and BiLSTM training in parallel using two terminals to save time.

---

#### Fine-tune Wav2Vec 2.0

```bash
python finetune_wav2vec.py
```

**What it does (2 phases):**

*Phase 1 — Feature extraction (runs ONCE, ~14 min):*
- Loads `facebook/wav2vec2-base` (380 MB, downloads automatically)
- Runs all 1728 RAVDESS files through frozen Wav2Vec encoder
- Saves 768-dimensional embeddings to `outputs/wav2vec_embeddings.npz`
- Next run skips this phase (uses cached embeddings)

*Phase 2 — Classifier training (~2 min):*
- Trains lightweight 3-layer MLP on saved embeddings
- Saves best classifier to `outputs/wav2vec_finetuned/best_model.pt`

**Expected output:**
```
Using device: cuda   (or cpu)
Phase 1: Extracting embeddings...
Phase 2: Training classifier...
✅  Wav2Vec Fine-tuned Test Accuracy: 92.20%
```

**Time:** ~20 min total (extraction once + classifier training)

---

#### Launch Full Demo

> ✅ **Pre-trained models are included** in `outputs/` folder.
> You can skip training and directly run `python demo_v2.py` to launch the demo.
> To retrain from scratch, follow the Running the Project section.

```bash
python demo_v2.py
```

Opens browser at: `http://127.0.0.1:7860`

The demo has 5 tabs (see [Demo Usage](#demo-usage) section below).

---

## Model Architectures

### CNN Architecture

```
Input (120 × 130 × 1)   ← MFCC + Delta + Delta² feature map
    │
    ├─ Conv2D(32, 3×3) → BatchNorm → MaxPool(2×2) → Dropout(0.25)
    ├─ Conv2D(64, 3×3) → BatchNorm → MaxPool(2×2) → Dropout(0.25)
    ├─ Conv2D(128, 3×3) → BatchNorm → MaxPool(2×2) → Dropout(0.30)
    ├─ Conv2D(256, 3×3) → BatchNorm → GlobalAvgPool → Dropout(0.40)
    ├─ Dense(256, ReLU) → Dropout(0.40)
    └─ Dense(5, Softmax) → Emotion
```

### BiLSTM Architecture

```
Input (130 × 120)   ← 130 time steps, 120 features per step
    │
    ├─ LayerNormalization
    ├─ BiLSTM(128, return_sequences=True) → Dropout(0.30)
    ├─ BiLSTM(64, return_sequences=True) → Dropout(0.30)
    ├─ BiLSTM(32, return_sequences=False) → Dropout(0.30)
    ├─ Dense(128, ReLU) → Dropout(0.40)
    └─ Dense(5, Softmax) → Emotion
```

### Wav2Vec 2.0 Architecture

```
Raw Audio (16kHz, 3 sec)
    │
    ├─ Wav2Vec2 CNN Feature Extractor (FROZEN)
    ├─ Wav2Vec2 Transformer Encoder (12 layers, 768 hidden)
    ├─ Mean pooling over time → (768,) embedding
    ├─ Linear(768→512) → BatchNorm → ReLU → Dropout(0.3)
    ├─ Linear(512→256) → BatchNorm → ReLU → Dropout(0.3)
    └─ Linear(256→5) → Softmax → Emotion
```

### Feature Extraction Pipeline

```
Raw Audio (.wav)
    │
    ├─ Load at 22050 Hz (CNN/LSTM) or 16000 Hz (Wav2Vec)
    ├─ Pad/trim to 3 seconds
    │
    ├─ MFCC (40 coefficients)      ┐
    ├─ Delta MFCC (40)             ├─ Stack → (120, 130) feature map
    └─ Delta-Delta MFCC (40)       ┘
    
    Data Augmentation (training only):
    ├─ Original signal
    ├─ + Gaussian noise (σ=0.005)
    ├─ Pitch shift +2 semitones
    ├─ Pitch shift -2 semitones
    └─ Time stretch (rate=0.9)
    → 5× dataset expansion: 1728 → 8640 samples
```

---

## Results

### Accuracy Summary

| Model | Test Accuracy | Neutral F1 | Happy F1 | Sad F1 | Angry F1 | Fearful F1 |
|---|---|---|---|---|---|---|
| CNN | 96.47% | 0.95 | 0.97 | 0.95 | 0.99 | 0.96 |
| BiLSTM | 96.76% | 0.95 | 0.96 | 0.97 | 0.97 | 0.98 |
| Wav2Vec (fine-tuned) | 92.20% | 0.84 | 0.91 | 0.92 | 0.95 | 0.95 |

### Key Observations

1. **BiLSTM slightly outperforms CNN** — temporal modeling captures how emotions evolve over time in speech.
2. **CNN and BiLSTM both exceed 96%** — MFCC + Delta + Delta² features are very discriminative on RAVDESS.
3. **Wav2Vec achieves 92%** without accessing raw labels during pre-training — demonstrates power of self-supervised learning.
4. **Domain mismatch** — all models perform well on RAVDESS studio recordings but struggle with casual microphone input (known open research problem). Future work: multi-corpus training with IEMOCAP + CREMA-D.

---

## Demo Usage

Launch: `python demo_v2.py` → open `http://127.0.0.1:7860`

### Tab 1 — CNN Model
Record voice or upload .wav file → CNN predicts emotion with confidence bar.

### Tab 2 — BiLSTM Model  
Same interface, uses BiLSTM model instead.

### Tab 3 — Wav2Vec 2.0
Uses fine-tuned Wav2Vec model. Better on diverse real-world speech.

### Tab 4 — Model Comparison (best for presentation!)
Upload ONE audio file → all 3 models predict simultaneously side by side.

### Tab 5 — Feature Visualizer
Shows waveform + Mel Spectrogram + MFCC visualization for any audio file.

### Recommended Test Files (from RAVDESS dataset)

```bash
# Run these to find good demo files:
find data/RAVDESS -name "*-03-*" | head -1   # Happy
find data/RAVDESS -name "*-05-*" | head -1   # Angry
find data/RAVDESS -name "*-04-*" | head -1   # Sad
find data/RAVDESS -name "*-06-*" | head -1   # Fearful
find data/RAVDESS -name "*-01-01-*" | head -1  # Neutral
```

> **Note:** Models are trained on RAVDESS studio recordings. Use RAVDESS test files for reliable demo predictions. Real microphone input may show lower confidence due to domain mismatch.

---

## File Descriptions

| File | Purpose | Run order |
|---|---|---|
| `config.py` | Central config — all paths, hyperparameters | — |
| `data_loader.py` | Load RAVDESS, extract features, augment | used by train scripts |
| `model.py` | CNN model definition | used by train.py |
| `model_lstm.py` | BiLSTM model definition | used by train_lstm.py |
| `train.py` | Train CNN, save model + plots | Step 1 |
| `train_lstm.py` | Train BiLSTM, save model + plots | Step 2 |
| `finetune_wav2vec.py` | Fine-tune Wav2Vec2 on RAVDESS | Step 3 |
| `predict_wav2vec.py` | Wav2Vec inference (auto-detects fine-tuned vs pretrained) | used by demo |
| `demo_v2.py` | Full 5-tab Gradio demo — all 3 models | Step 4 |
| `demo.py` | Simple CNN-only demo (backup) | optional |

---

## Troubleshooting

### "No .wav files found"
```
Solution: Check dataset path in config.py → DATA_DIR
          Verify: ls data/RAVDESS/ shows Actor_01 ... Actor_24
```

### "CUDA not available"
```
Solution A (update GPU driver):
  Download latest NVIDIA driver from https://www.nvidia.com/Download/index.aspx

Solution B (install CPU PyTorch):
  pip uninstall torch torchvision torchaudio -y
  pip install torch torchvision torchaudio
  (Training will use CPU — slower but works)
```

### "ser_cnn_model.h5 not found" when running demo
```
Solution: Run python train.py first before launching demo_v2.py
```

### Gradio "source" keyword error
```
Solution: You have Gradio 6.x. Run demo_v2.py (not demo.py)
          demo_v2.py uses sources=["microphone"] (Gradio 6 syntax)
```

### Wav2Vec Phase 1 takes too long
```
Solution: Phase 1 runs ONCE and caches to outputs/wav2vec_embeddings.npz
          Subsequent runs skip Phase 1 automatically.
          If interrupted, delete the .npz file and restart.
```

### TensorFlow/PyTorch version conflict
```
Solution: TensorFlow and PyTorch are used independently.
          CNN/BiLSTM use TensorFlow. Wav2Vec uses PyTorch.
          They do not conflict as long as Python 3.10 is used.
```

### "ModuleNotFoundError: No module named 'librosa'"
```
Solution: Make sure conda environment is activated:
          conda activate ser_env
          pip install librosa
```

---

## References

1. Livingstone S.R. & Russo F.A. (2018). The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS). *PLOS ONE*. https://doi.org/10.1371/journal.pone.0196391

2. Baevski A., Zhou Y., Mohamed A. & Auli M. (2020). wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations. *NeurIPS 2020*. https://arxiv.org/abs/2006.11477

3. Han K., Yu D. & Tashev I. (2014). Speech Emotion Recognition Using Deep Neural Network and Extreme Learning Machine. *Interspeech 2014*.

4. Hochreiter S. & Schmidhuber J. (1997). Long Short-Term Memory. *Neural Computation, 9(8)*, 1735–1780.

5. LeCun Y., Bengio Y. & Hinton G. (2015). Deep learning. *Nature, 521*, 436–444.

---

## Acknowledgements

- RAVDESS dataset: Livingstone & Russo (2018), Kaggle mirror by uwrfkaggler
- Wav2Vec 2.0 pretrained model: Facebook AI Research via HuggingFace
- Gradio demo framework: Hugging Face

---


