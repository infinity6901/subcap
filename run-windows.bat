@echo off
setlocal EnableDelayedExpansion
rem Starts AniSub and makes sure what it needs is there: a suitable Python environment, the Python packages (checked on
rem every start, so an update that needs a new one just works), the NVIDIA libraries when there is an NVIDIA card, and
rem ffmpeg (AniSub fetches it by itself when it is missing).
rem The speech libraries only exist for Python 3.10 to 3.13, so those are looked for first (the newest Python,
rem for example 3.14 or 3.15, usually has no builds of them yet).
cd /d "%~dp0"
if exist .venv\Scripts\python.exe goto packages

set "PY="
for %%V in (3.13 3.12 3.11 3.10) do (
  if not defined PY (
    py -%%V -c "import sys" >nul 2>nul
    if not errorlevel 1 set "PY=py -%%V"
  )
)
if not defined PY (
  echo AniSub needs Python 3.10, 3.11, 3.12 or 3.13. Newer versions do not work yet.
  echo Install Python 3.12 from https://www.python.org/downloads/windows/ and run this again.
  pause
  exit /b 1
)
echo Using !PY!
!PY! -m venv .venv
if errorlevel 1 (
  pause
  exit /b 1
)
.venv\Scripts\python -m pip install --upgrade pip >nul

:packages
echo Checking the Python packages...
.venv\Scripts\python -m pip install -q -r requirements.txt
if errorlevel 1 (
  echo Install failed. If this was the first run, the half-made environment is removed so the next run starts clean.
  if not exist .venv\.ok rmdir /s /q .venv
  pause
  exit /b 1
)
echo ok> .venv\.ok

where nvidia-smi >nul 2>nul
if not errorlevel 1 (
  if defined ANISUB_NO_GPU_INSTALL (
    echo NVIDIA card found, GPU libraries skipped ^(ANISUB_NO_GPU_INSTALL is set^).
  ) else (
    echo NVIDIA card found: checking the GPU libraries. The first time this downloads about 1 GB and can take 10 to 30 minutes
    echo on a slow connection; the progress is shown below. Later starts skip it.
    .venv\Scripts\python -m pip install --progress-bar on -r requirements-gpu.txt
    if errorlevel 1 echo The GPU libraries could not be installed; AniSub will use the processor.
  )
)

.venv\Scripts\python -X faulthandler -m anisub.server
echo.
echo AniSub stopped (exit code %errorlevel%). If it was not you, send this window's text and data\crash.log.
pause
