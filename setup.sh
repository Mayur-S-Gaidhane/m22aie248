#!/usr/bin/env bash
# setup.sh  ──  Run this ONCE to set up the full environment
# Usage:  bash setup.sh

set -e
echo "════════════════════════════════════════"
echo " SER Project – Environment Setup"
echo "════════════════════════════════════════"

# 1. Create & activate virtual environment
python3 -m venv venv
source venv/bin/activate

# 2. Upgrade pip
pip install --upgrade pip

# 3. Install Python dependencies
pip install -r requirements.txt

# 4. System audio libs (needed by librosa / soundfile)
sudo apt-get update -qq
sudo apt-get install -y ffmpeg libsndfile1

echo ""
echo "════════════════════════════════════════"
echo " Downloading RAVDESS Dataset via Kaggle"
echo "════════════════════════════════════════"
# Make sure you have ~/.kaggle/kaggle.json  (download from kaggle.com → Account → API)
mkdir -p data/RAVDESS
kaggle datasets download -d uwrfkaggler/ravdess-emotional-speech-audio \
      -p data/RAVDESS --unzip

echo ""
echo "✅  Setup complete!"
echo ""
echo "Next steps:"
echo "  source venv/bin/activate"
echo "  python train.py          # train the model (~15-20 min)"
echo "  python demo.py           # launch the live demo"
