@echo off
REM Start Cutroom at http://localhost:8790. Override the port with: set PORT=9000
REM Cutroom updates itself: each start pulls the newest version, and the app asks for a restart
REM (media\.restart) when an update is waiting and nothing is busy. This script runs from a temp copy,
REM because Windows reads .bat files line by line and an update may rewrite this file.
if "%CUTROOM_COPY%"=="1" goto main
set "CUTROOM_HOME=%~dp0"
set CUTROOM_COPY=1
del "%TEMP%\cutroom_run_*.bat" >nul 2>nul
set "CUTROOM_TMP=%TEMP%\cutroom_run_%RANDOM%.bat"
copy /y "%~f0" "%CUTROOM_TMP%" >nul
REM No "call": control moves to the copy for good, so this file is never read again.
"%CUTROOM_TMP%"

:main
setlocal
cd /d "%CUTROOM_HOME%"
if "%PORT%"=="" set PORT=8790

if exist .git (
  where git >nul 2>nul && (
    echo Checking for updates...
    git fetch -q origin main && git reset -q --hard origin/main
  )
)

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
if not "%CUTROOM_RESTARTED%"=="1" start "" /b cmd /c "timeout /t 5 >nul & start http://localhost:%PORT%"
REM Console output also goes to media\cutroom.log, so a crash leaves a trace.
if not exist media mkdir media
echo ==== Cutroom start %DATE% %TIME% ====>>media\cutroom.log
python -u -m uvicorn app.server:app --host 127.0.0.1 --port %PORT% 2>&1 | python -u -c "import sys;f=open(r'media\cutroom.log','a',buffering=1,encoding='utf-8',errors='replace');[(sys.stdout.write(l),sys.stdout.flush(),f.write(l)) for l in sys.stdin]"
if exist media\.restart (
  del media\.restart
  echo Updating and restarting Cutroom...
  set CUTROOM_COPY=
  set CUTROOM_RESTARTED=1
  "%CUTROOM_HOME%run.bat"
)
