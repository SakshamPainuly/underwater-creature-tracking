#!/bin/zsh
# Double-click to start the live sea-slug tracker, then it opens in your browser.
cd "$(dirname "$0")/../.."
PY=".venv-live/bin/python"
if [ ! -x "$PY" ]; then
  echo "Setting up Python (one time)..."
  BASE=/opt/anaconda3/bin/python
  [ -x "$BASE" ] || BASE=python3   # no Anaconda: Python 3.10+ from python.org
  "$BASE" -m venv --system-site-packages .venv-live && "$PY" -m pip install -q ultralytics==8.4.155 flask scipy
fi
( sleep 4; open "http://127.0.0.1:8600" ) &
"$PY" tritonia/live/app.py "$@"
