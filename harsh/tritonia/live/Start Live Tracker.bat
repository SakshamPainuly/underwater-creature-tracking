@echo off
rem Double-click to start the live sea-slug tracker, then it opens in your browser (Windows).
rem Needs Python 3.10+ from python.org (tick "Add python.exe to PATH") or Anaconda.
rem From a command prompt you can add options, e.g. "Start Live Tracker.bat" --weights my.pt --videos D:\clips
cd /d "%~dp0..\.."
set "PY=.venv-live\Scripts\python.exe"
if exist "%PY%" goto run

echo Setting up Python, one time only...
set "BASE="
where py >nul 2>nul && set "BASE=py -3"
if not defined BASE (where python >nul 2>nul && set "BASE=python")
if not defined BASE (
  echo Python was not found. Install it from python.org and tick "Add python.exe to PATH".
  pause
  exit /b 1
)
%BASE% -m venv --system-site-packages .venv-live || goto setup_failed
"%PY%" -m pip install -q ultralytics==8.4.155 flask scipy || goto setup_failed

:run
start "" /b "%PY%" -c "import time, webbrowser; time.sleep(4); webbrowser.open('http://127.0.0.1:8600')"
"%PY%" tritonia\live\app.py %*
pause
exit /b

:setup_failed
echo Setup failed. Delete the .venv-live folder in the harsh folder and try again.
pause
exit /b 1
