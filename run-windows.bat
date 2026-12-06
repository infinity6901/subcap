@echo off
rem Starts AniSub. The first run makes a private Python environment and installs what it needs (a few minutes).
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  python -m venv .venv || (echo Python 3.10 or newer is needed: https://www.python.org/downloads/ & pause & exit /b 1)
  .venv\Scripts\python -m pip install -r requirements.txt || (pause & exit /b 1)
)
where ffmpeg >nul 2>nul || echo ffmpeg was not found. Install it (winget install ffmpeg) and run this again.
.venv\Scripts\python -m anisub.server
pause
