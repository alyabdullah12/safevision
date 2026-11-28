@echo off
REM ============================================================
REM  AI VISION COMMAND CENTER — One-Click Launcher (Windows)
REM  Starts the Flask/SocketIO web dashboard and opens it in
REM  your default browser. Safe to double-click.
REM ============================================================
setlocal
cd /d "%~dp0"

echo ============================================================
echo   AI VISION COMMAND CENTER - Starting...
echo ============================================================

REM --- 1. Verify Python is available -------------------------------------
where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python was not found on PATH.
    echo         Install Python 3.9-3.12 from https://python.org and
    echo         make sure "Add Python to PATH" is checked during setup.
    pause
    exit /b 1
)

REM --- 2. Create a virtual environment on first run (optional but safer) -
if not exist "venv\Scripts\python.exe" (
    echo [INFO] Creating virtual environment ^(first run only^)...
    python -m venv venv
)

set "PYEXE=python"
if exist "venv\Scripts\python.exe" set "PYEXE=venv\Scripts\python.exe"

REM --- 3. Verify / install dependencies -----------------------------------
echo [INFO] Checking dependencies...
"%PYEXE%" -c "import flask, flask_socketio, cv2, ultralytics" >nul 2>nul
if errorlevel 1 (
    echo [INFO] Installing dependencies from requirements.txt ^(this can take a few minutes on first run^)...
    "%PYEXE%" -m pip install --upgrade pip >nul
    "%PYEXE%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Dependency installation failed. See the messages above.
        pause
        exit /b 1
    )
)

REM --- 4. Ensure required folders exist -----------------------------------
if not exist "evidence" mkdir "evidence"
if not exist "logs" mkdir "logs"
if not exist "recordings" mkdir "recordings"
if not exist "uploads" mkdir "uploads"
if not exist "models" mkdir "models"

REM --- 5. Check if SafeVision is already running on port 5000 ----------------
curl.exe -s http://127.0.0.1:5000/api/health | findstr "1.2.0-cls" >nul
if not errorlevel 1 (
    echo ============================================================
    echo   AI Vision Command Center is ALREADY running on port 5000!
    echo   Opening dashboard in browser: http://localhost:5000
    echo ============================================================
    start "" http://localhost:5000
    ping 127.0.0.1 -n 2 >nul
    exit /b 0
)

REM --- 6. Credentials -------------------------------------------------------
set "AIVISION_PASSWORD=11112222"
set "AIVISION_MANAGER_PASSWORD=11112222"
REM Optional: set "FLASK_SECRET_KEY=change-me-to-random-hex"

REM --- 7. Launch browser in background, then run server in this window -------
echo ============================================================
echo   AI VISION COMMAND CENTER
echo   Retail Suspicious Activity Detection System
echo ============================================================
echo [INFO] Server starting on http://localhost:5000 ...
echo [INFO] Your browser will open automatically in 2 seconds.
echo [INFO] Press Ctrl+C in this window to stop the server anytime.
echo ============================================================

start "" cmd /c "ping 127.0.0.1 -n 3 >nul & start http://localhost:5000"
"%PYEXE%" app.py
