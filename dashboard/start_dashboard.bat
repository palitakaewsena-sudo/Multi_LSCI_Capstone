@echo off
cd /d "%~dp0.."
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" "dashboard\run_dashboard.py"
) else (
    echo [ERROR] .venv\Scripts\pythonw.exe not found
    pause
)
