#!/bin/bash
# Quick Start Guide for CBC Lab Report OCR Extractor

echo "=========================================="
echo "CBC Lab Report OCR - Setup Guide"
echo "=========================================="

# Check Python installation
echo ""
echo "[1/4] Checking Python installation..."
python --version
if [ $? -ne 0 ]; then
    echo "❌ Python is not installed. Please install Python 3.8 or higher."
    exit 1
fi

# Install Python dependencies
echo ""
echo "[2/4] Installing Python dependencies..."
pip install -r requirements.txt
if [ $? -ne 0 ]; then
    echo "❌ Failed to install Python dependencies."
    exit 1
fi

# Install Node.js dependencies
echo ""
echo "[3/4] Installing Node.js dependencies..."
cd frontend
npm install
if [ $? -ne 0 ]; then
    echo "❌ Failed to install Node.js dependencies."
    cd ..
    exit 1
fi
cd ..

echo ""
echo "=========================================="
echo "✅ Setup Complete!"
echo "=========================================="
echo ""
echo "To start the application:"
echo ""
echo "1. Start the Backend (in a new terminal):"
echo "   python ocr_api.py"
echo ""
echo "2. Start the Frontend (in another terminal):"
echo "   cd frontend && npm start"
echo ""
echo "The app will open at http://localhost:3000"
echo ""
