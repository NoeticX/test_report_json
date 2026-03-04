@echo off
REM Quick Start Guide for CBC Lab Report OCR Extractor

echo.
echo ==========================================
echo CBC Lab Report OCR - Setup Guide
echo ==========================================
echo.

REM Check Python installation
echo [1/4] Checking Python installation...
python --version
if errorlevel 1 (
    echo Failed to find Python. Please install Python 3.8 or higher.
    pause
    exit /b 1
)

REM Install Python dependencies
echo.
echo [2/4] Installing Python dependencies...
pip install -r requirements.txt
if errorlevel 1 (
    echo Failed to install Python dependencies.
    pause
    exit /b 1
)

REM Install Node.js dependencies
echo.
echo [3/4] Installing Node.js dependencies...
cd frontend
npm install
if errorlevel 1 (
    echo Failed to install Node.js dependencies.
    cd ..
    pause
    exit /b 1
)
cd ..

echo.
echo ==========================================
echo Setup Complete!
echo ==========================================
echo.
echo To start the application:
echo.
echo 1. Start the Backend (in a new terminal):
echo    python ocr_api.py
echo.
echo 2. Start the Frontend (in another terminal):
echo    cd frontend && npm start
echo.
echo The app will open at http://localhost:3000
echo.
pause
