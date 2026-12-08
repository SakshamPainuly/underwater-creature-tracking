#!/bin/zsh
# Double-click to start the live sea-slug tracker, then it opens in your browser.
cd "$(dirname "$0")/../.."
PY=".venv-live/bin/python"
if [ ! -x "$PY" ]; then
  echo "Setting up Python (one time)..."
  /opt/anaconda3/bin/python -m venv --system-site-packages .venv-live && "$PY" -m pip install -q ultralytics flask
fi
( sleep 4; open "http://127.0.0.1:8600" ) &
"$PY" tritonia/live/app.py "$@"
