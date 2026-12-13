@echo off
rem Double-click to start the lobster detector (Windows). It opens in your browser.
rem Needs Python 3.10+ from python.org (tick "Add python.exe to PATH"). The first start installs the
rem packages into .venv and downloads the model, which takes several minutes.
cd /d "%~dp0.."
set "PY=.venv\Scripts\python.exe"
set "MODEL=weights\E027_best.pt"
set "URL=https://github.com/SakshamPainuly/underwater-creature-tracking/releases/download/lobster-models-v1/E027_best.pt"
if exist ".venv\gui_ready.txt" goto model

echo Setting up, one time only. This takes several minutes...
set "BASE="
where py >nul 2>nul && set "BASE=py -3"
if not defined BASE (where python >nul 2>nul && set "BASE=python")
if not defined BASE (
  echo Python was not found. Install it from python.org and tick "Add python.exe to PATH".
  pause
  exit /b 1
)
if not exist "%PY%" (%BASE% -m venv .venv || goto failed)
"%PY%" -m pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cpu || goto failed
"%PY%" -m pip install -r requirements-gui.txt || goto failed
echo ready> ".venv\gui_ready.txt"

:model
if exist "%MODEL%" goto run
echo Downloading the lobster model (53 MB)...
if not exist weights mkdir weights
curl -fL -o "%MODEL%.part" "%URL%" || goto failed
move /y "%MODEL%.part" "%MODEL%" >nul || goto failed

:run
"%PY%" -m streamlit run scripts\gui_app.py --server.address localhost --server.showEmailPrompt false --browser.gatherUsageStats false
pause
exit /b

:failed
echo Setup did not finish. Check the internet connection and the message above, then try again.
pause
exit /b 1
