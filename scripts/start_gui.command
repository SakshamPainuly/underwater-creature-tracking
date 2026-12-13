#!/bin/bash
# Double-click to start the lobster detector (Mac). It opens in your browser.
# Needs Python 3.10+ from python.org. The first start installs the packages into .venv and downloads
# the model, which takes several minutes.
cd "$(dirname "$0")/.." || exit 1
PY=".venv/bin/python"
MODEL="weights/E027_best.pt"
URL="https://github.com/SakshamPainuly/underwater-creature-tracking/releases/download/lobster-models-v1/E027_best.pt"
fail() { echo "Setup did not finish. Check the internet connection and the message above, then try again."; exit 1; }

if [ ! -f .venv/gui_ready.txt ]; then
  echo "Setting up, one time only. This takes several minutes..."
  python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' || { echo "Python 3.10 or newer is needed: install it from python.org."; exit 1; }
  [ -x "$PY" ] || python3 -m venv .venv || fail
  "$PY" -m pip install torch==2.14.0 torchvision==0.29.0 || fail
  "$PY" -m pip install -r requirements-gui.txt || fail
  echo ready > .venv/gui_ready.txt
fi
if [ ! -f "$MODEL" ]; then
  echo "Downloading the lobster model (53 MB)..."
  mkdir -p weights
  curl -fL -o "$MODEL.part" "$URL" && mv "$MODEL.part" "$MODEL" || fail
fi
"$PY" -m streamlit run scripts/gui_app.py --server.address localhost --server.showEmailPrompt false --browser.gatherUsageStats false
