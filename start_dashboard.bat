@echo off
title Name That LLM - Forensic Authorship Studio
cd /d "%~dp0"

echo ==================================================
echo   Name That LLM - Forensic Authorship Studio
echo ==================================================
echo Starting FastAPI server on http://127.0.0.1:7860 ...
echo Press Ctrl+C in this window to stop the server.
echo.

start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:7860"

py -3.11 demo\web_app.py
if errorlevel 1 (
    echo.
    echo [Fallback] Trying default python...
    python demo\web_app.py
)
pause
