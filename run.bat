@echo off
title AutoNav Vision SLAM
echo ===================================================
echo   AutoNav Vision SLAM - local start
echo ===================================================
echo.
if not exist myenv\Scripts\python.exe (
    echo [setup] Python environment "myenv" not found. Create it first:
    echo         python -m venv myenv ^&^& myenv\Scripts\pip install -r backend\requirements-dev.txt
    pause
    exit /b 1
)

echo [1/2] Starting the backend (FastAPI + SLAM) on http://localhost:8000 ...
start "AutoNav backend" cmd /k "cd backend && ..\myenv\Scripts\python.exe -m autonav"

timeout /t 3 /nobreak > nul

echo [2/2] Starting the dashboard on http://localhost:5173 ...
start "AutoNav dashboard" cmd /k "cd frontend && npm run dev"

echo.
echo Open http://localhost:5173 in your browser.
echo API docs: http://localhost:8000/docs
pause
