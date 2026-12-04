@echo off
REM Start Cutroom at http://localhost:8790. Override the port with: set PORT=9000
setlocal
cd /d "%~dp0"
if "%PORT%"=="" set PORT=8790

where ffmpeg >nul 2>nul
if errorlevel 1 (
  echo FFmpeg not found. Install it with:  winget install Gyan.FFmpeg
  echo Then close and reopen this window.
  pause
  exit /b 1
)
where python >nul 2>nul
if errorlevel 1 (
  echo Python not found. Install it with:  winget install Python.Python.3.12
  echo Then close and reopen this window.
  pause
  exit /b 1
)

if not exist .venv (
  echo First run: setting up, this takes a minute...
  python -m venv .venv
)
call .venv\Scripts\activate.bat
python -m pip install -q -r requirements.txt

echo.
echo Cutroom running at http://localhost:%PORT%  (close this window to stop)
start "" /b cmd /c "timeout /t 5 >nul & start http://localhost:%PORT%"
REM Console output also goes to media\cutroom.log, so a crash leaves a trace.
if not exist media mkdir media
echo ==== Cutroom start %DATE% %TIME% ====>>media\cutroom.log
python -u -m uvicorn app.server:app --host 127.0.0.1 --port %PORT% 2>&1 | python -u -c "import sys;f=open(r'media\cutroom.log','a',buffering=1,encoding='utf-8',errors='replace');[(sys.stdout.write(l),sys.stdout.flush(),f.write(l)) for l in sys.stdin]"
