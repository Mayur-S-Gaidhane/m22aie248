import os

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(BASE_DIR, "data", "RAVDESS")
OUTPUT_DIR  = os.path.join(BASE_DIR, "outputs")
MODEL_PATH  = os.path.join(OUTPUT_DIR, "ser_cnn_model.h5")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── RAVDESS emotion mapping ────────────────────────────────────────────────
# filename token index 2 → emotion code
EMOTION_MAP = {
    "01": "neutral",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
}
EMOTIONS    = ["neutral", "happy", "sad", "angry", "fearful"]
NUM_CLASSES = len(EMOTIONS)

# ── Audio / feature settings ───────────────────────────────────────────────
SAMPLE_RATE  = 22050
DURATION     = 3          # seconds – clips are padded / trimmed to this
N_MFCC       = 40
MAX_LEN      = 130        # ~3 s at 22050 with hop_length=512

# ── Training ───────────────────────────────────────────────────────────────
TEST_SIZE    = 0.20
VAL_SIZE     = 0.10
BATCH_SIZE   = 32
EPOCHS       = 50
LEARNING_RATE = 1e-3
RANDOM_STATE  = 42
