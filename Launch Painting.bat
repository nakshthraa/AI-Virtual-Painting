
@echo off
title AI Virtual Painting - Creative Studio
cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
    echo ERROR: Virtual environment not found.
    pause
    exit /b 1
)

if not exist "main.py" (
    echo ERROR: main.py not found.
    pause
    exit /b 1
)

echo Launching AI Virtual Painting...
"venv\Scripts\python.exe" main.py

if errorlevel 1 (
    echo.
    echo The application closed with an error.
    pause
)
