# QSVM Financial Prediction - Setup and Run Instructions

## Project Structure

```
project/
├── src/
│   ├── __init__.py          # Make src a Python package
│   ├── qsvm.py              # Quantum SVM implementation (use corrected version)
│   ├── data_loader.py       # Data loading and preprocessing
│   └── evaluation.py        # Statistical evaluation
├── main.py                  # Entry point
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## Installation

### 1. Create Virtual Environment (Recommended)

```bash
# Using venv (Python 3.8-3.11 recommended)
python3 -m venv qsvm_env
source qsvm_env/bin/activate  # On Windows: qsvm_env\Scripts\activate

# OR using conda
conda create -n qsvm_env python=3.10
conda activate qsvm_env
```

### 2. Install Dependencies

#### Option A: CPU-Only Installation (Recommended for Testing)

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

#### Option B: GPU-Accelerated Installation (NVIDIA GPUs only)

```bash
pip install --upgrade pip

# Install CUDA toolkit first (if not already installed)
# See: https://developer.nvidia.com/cuda-downloads

# Install Qiskit with GPU support
pip install numpy pandas scipy scikit-learn yfinance matplotlib seaborn
pip install qiskit==0.45.0
pip install qiskit-aer-gpu==0.13.0  # GPU-accelerated Aer
pip install qiskit-machine-learning==0.7.0
pip install qiskit-algorithms==0.3.0
```

**Note**: GPU acceleration requires:
- NVIDIA GPU with CUDA support (Compute Capability 3.5+)
- CUDA Toolkit 11.2 or later
- cuQuantum SDK (optional, for better performance)

### 3. Verify GPU Installation (Optional)

```bash
python -c "from qiskit_aer import AerSimulator; backend = AerSimulator(method='statevector', device='GPU'); print('GPU support: AVAILABLE')"
```

If GPU is not available, the code will automatically fall back to CPU.

## Running the Project

### Basic Run (Default Configuration)

```bash
# Make sure you're in the project root directory
python main.py
```

This will:
1. Fetch financial data (S&P 500, crypto, forex, FRED indicators)
2. Calculate technical indicators
3. Apply PCA for dimensionality reduction
4. Train QSVM with 10 independent runs and 5-fold CV
5. Compare with classical baselines (SVM, Random Forest, LSTM)
6. Display results with 95% confidence intervals

### Expected Output

```
======================================================================
Quantum-Enhanced Support Vector Machine for Financial Prediction
Matching Conference Paper Methodology
======================================================================

📊 Loading Financial Data...
Fetching S&P 500 stocks...
Fetching cryptocurrencies...
Fetching forex pairs...
Fetching FRED economic indicators...
✓ Fetched data from X sources
✓ Total rows: XXXX

✓ Total samples loaded: XXXX
✓ Feature dimension (after PCA): 8

Class Distribution:
  Class 0: XXXX samples (XX.X%)
  Class 1: XXXX samples (XX.X%)

🔧 Initializing QSVM Model...
✓ AerSimulator created with GPU acceleration (method=statevector)
✓ QSVM initialized successfully

======================================================================
STATISTICAL VALIDATION (Matching Conference Paper)
======================================================================
Independent Runs: 10
Cross-Validation: Stratified 5-fold
Random Seed: 42
======================================================================

--- Run 1/10 ---
...

======================================================================
EXPERIMENTAL RESULTS (Mean ± 95% Confidence Interval)
======================================================================

📊 Quantum-Enhanced SVM (QSVM):
  Accuracy:  0.XXXX ± 0.XXXX (XX.XX%)
  Precision: 0.XXXX ± 0.XXXX (XX.XX%)
  Recall:    0.XXXX ± 0.XXXX (XX.XX%)
  F1-Score:  0.XXXX ± 0.XXXX (XX.XX%)

📊 Classical SVM (RBF Kernel):
  Accuracy:  0.XXXX ± 0.XXXX (XX.XX%)

📈 QSVM Advantage over Classical SVM: +X.XX percentage points

📊 McNemar's Test (QSVM vs SVM):
  Chi-square statistic: X.XXXX
  p-value: 0.XXXX
  ✓ Statistically significant difference (p < 0.05)

🔧 Resource Analysis:
  Qubits: 8
  Circuit Depth: XX
  Two-qubit Gates: XX
  Shots: 1024
  Feature Map Reps: 2
  Ansatz Reps: 3
  Entanglement: linear

======================================================================
⏱️  Total execution time: XXX.XX seconds (X.XX minutes)
======================================================================
```

## Execution Time Estimates

| Configuration | Dataset Size | CPU Time | GPU Time |
|--------------|--------------|----------|----------|
| 8 qubits, 500 samples | ~500 | ~30-60 min | ~15-30 min |
| 8 qubits, 1000 samples | ~1000 | ~60-120 min | ~30-60 min |
| 8 qubits, 2000 samples | ~2000 | ~120-240 min | ~60-120 min |

*Note: Times vary based on hardware, data complexity, and number of CV folds*

## Customization

### Modify Hyperparameters

Edit `main.py`:

```python
# Change number of qubits (must match PCA components)
qsvm_template = HybridQSVM(
    n_qubits=8,      # 4, 8, or 16 recommended
    max_iter=200,    # Optimizer iterations
    use_noise=False, # Set True for NISQ noise simulation
    shots=1024       # 1024, 2048, 4096, or 8192
)

# Change cross-validation settings
results = evaluate_with_cv(
    X, y,
    qsvm_template,
    n_runs=10,       # Number of independent runs
    n_folds=5,       # K-fold CV
    random_seed=42   # Random seed for reproducibility
)
```

### Modify Data Loading

Edit `data_loader.py`:

```python
# Change date range
loader = DataLoader(
    start_date='2020-01-01',  # Start date
    end_date='2023-01-01',    # End date
    n_components=8            # PCA components (must match n_qubits)
)

# Change stock tickers
self.stocks = ['AAPL', 'MSFT', 'GOOGL', ...]  # Add your tickers
```

## Troubleshooting

### Issue: "Cannot import ZZFeatureMap"

**Solution**: Ensure correct Qiskit version
```bash
pip install qiskit==0.45.0 --force-reinstall
```

### Issue: GPU not detected

**Solution**: 
1. Verify CUDA installation: `nvcc --version`
2. Check GPU availability: `nvidia-smi`
3. Reinstall qiskit-aer-gpu: `pip install qiskit-aer-gpu==0.13.0 --force-reinstall`
4. The code will automatically fall back to CPU if GPU is unavailable

### Issue: "Memory error" during execution

**Solution**: 
1. Reduce training sample size in `evaluation.py`:
   ```python
   max_train = min(200, len(X_train_fold))  # Reduce from 300 to 200
   ```
2. Reduce number of runs or folds:
   ```python
   results = evaluate_with_cv(X, y, qsvm_template, n_runs=5, n_folds=3)
   ```

### Issue: Data fetching fails

**Solution**:
1. Check internet connection
2. Yahoo Finance may rate-limit requests. Try:
   ```python
   import time
   time.sleep(1)  # Add delay between requests
   ```
3. Use cached data if available

### Issue: Very slow execution

**Solution**:
1. Enable GPU acceleration (see GPU installation above)
2. Reduce dataset size temporarily for testing
3. Use fewer CV folds (e.g., 3 instead of 5)
4. Reduce number of independent runs (e.g., 3 instead of 10)

## Performance Optimization Tips

1. **Use GPU**: 5-10x speedup for quantum simulations
2. **Reduce shots**: Use 1024 shots instead of 8192 for faster (but noisier) results
3. **Limit training samples**: Use 200-300 samples per fold instead of more
4. **Parallel execution**: Enable `n_jobs=-1` in scikit-learn classifiers
5. **Cache data**: Save preprocessed data to avoid re-fetching

## Citation

If you use this code, please cite the conference paper:

```bibtex
@inproceedings{reddy2024quantum,
  title={Quantum-Enhanced Support Vector Machine for High-Dimensional Financial Market Prediction},
  author={Reddy, Prajwal S S and Gunjal, Samyama G H and Ramya, R S and Bhat, Nayana G},
  booktitle={Conference Proceedings},
  year={2024}
}
```

## License

This code is provided for research and educational purposes.

## Support

For issues and questions:
1. Check this README first
2. Review the conference paper for methodology details
3. Check Qiskit documentation: https://qiskit.org/documentation/
4. Create an issue in your repository