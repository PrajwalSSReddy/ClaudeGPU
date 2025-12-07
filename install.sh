#!/bin/bash
# QSVM Installation Script for Linux/Mac
# Run with: bash install.sh

echo "========================================================================"
echo "QSVM Financial Prediction - Installation Script"
echo "========================================================================"

# Check python3 version
echo ""
echo "Checking python3 version..."
python33 --version

# Create virtual environment
echo ""
echo "Creating virtual environment..."
python33 -m venv qsvm_env
echo "✓ Virtual environment created"

# Activate virtual environment
echo ""
echo "Activating virtual environment..."
source qsvm_env/bin/activate
echo "✓ Virtual environment activated"

# Upgrade pip
echo ""
echo "Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo ""
echo "Installing dependencies..."
echo "This may take several minutes..."

# Option: CPU-only or GPU
read -p "Do you have an NVIDIA GPU for acceleration? (y/n): " gpu_choice

if [ "$gpu_choice" = "y" ] || [ "$gpu_choice" = "Y" ]; then
    echo ""
    echo "Installing with GPU support..."
    pip install numpy pandas scipy scikit-learn yfinance matplotlib seaborn
    pip install qiskit==0.45.0
    pip install qiskit-aer-gpu==0.13.0
    pip install qiskit-machine-learning==0.7.0
    pip install qiskit-algorithms==0.3.0
    echo "✓ GPU-enabled packages installed"
else
    echo ""
    echo "Installing CPU-only packages..."
    pip install -r requirements.txt
    echo "✓ CPU packages installed"
fi

# Create src/__init__.py if it doesn't exist
echo ""
echo "Setting up project structure..."
mkdir -p src
touch src/__init__.py
echo "✓ Project structure ready"

# Run environment check
echo ""
echo "Running environment check..."
python3 check_environment.py

echo ""
echo "========================================================================"
echo "Installation Complete!"
echo "========================================================================"
echo ""
echo "To activate the environment in future sessions:"
echo "  source qsvm_env/bin/activate"
echo ""
echo "To run the project:"
echo "  python3 main.py"
echo ""
echo "To deactivate the environment:"
echo "  deactivate"
echo "========================================================================"