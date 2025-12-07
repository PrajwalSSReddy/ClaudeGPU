"""
Main execution script for Quantum-Enhanced Support Vector Machine
Matching conference paper methodology with rigorous statistical validation.
Updated with fallback to synthetic data if Yahoo Finance fails.
"""
import sys
import os
import time
import numpy as np

# Add src to python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_loader import DataLoader
from qsvm import HybridQSVM
from evaluation import evaluate_with_cv, print_results

def main():
    print("="*70)
    print("Quantum-Enhanced Support Vector Machine for Financial Prediction")
    print("Matching Conference Paper Methodology")
    print("="*70)
    
    # 1. Load and Prepare Data
    print("\n📊 Loading Financial Data...")
    loader = DataLoader()
    
    # Try to fetch real data, fallback to synthetic if fails
    try:
        df = loader.fetch_data()
    except ValueError as e:
        print(f"\n⚠️  Real data fetch failed: {e}")
        user_input = input("\nGenerate synthetic data for testing? (y/n): ").strip().lower()
        
        if user_input == 'y':
            df = loader.generate_synthetic_data(n_samples=2000)
        else:
            print("\n❌ Cannot proceed without data. Exiting.")
            print("\nTroubleshooting tips:")
            print("1. Check internet: ping -c 3 google.com")
            print("2. Update yfinance: pip install --upgrade yfinance")
            print("3. Try again later (Yahoo Finance may be temporarily down)")
            print("4. Or run with synthetic data: answer 'y' when prompted")
            return
    except Exception as e:
        print(f"❌ Unexpected error in data loading: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Prepare data
    try:
        X, y = loader.prepare_data(df)
    except Exception as e:
        print(f"❌ Error in data preparation: {e}")
        import traceback
        traceback.print_exc()
        return

    print(f"\n✓ Total samples loaded: {len(X)}")
    print(f"✓ Feature dimension (after PCA): {X.shape[1]}")
    
    # Report class distribution
    unique, counts = np.unique(y, return_counts=True)
    print(f"\nClass Distribution:")
    for label, count in zip(unique, counts):
        print(f"  Class {label}: {count} samples ({count/len(y)*100:.1f}%)")
    
    # 2. Initialize QSVM Model (matching paper configuration)
    print("\n🔧 Initializing QSVM Model...")
    print("Configuration (matching paper):")
    print("  - ZZFeatureMap: reps=2, linear entanglement")
    print("  - RealAmplitudes: reps=3, linear entanglement")
    print("  - Optimizer: COBYLA (max 200 iterations)")
    print("  - Backend: Qiskit Aer simulator")
    print("  - Shots: 1024")
    
    # Initialize model template (will be cloned for each CV fold)
    qsvm_template = HybridQSVM(
        n_qubits=8,
        max_iter=200,  # Paper: 200 iterations
        use_noise=False,  # Set to True for NISQ noise simulation
        shots=1024  # Paper: 1024-8192 shots
    )
    
    # Get resource information
    resource_info = qsvm_template.get_resource_info()
    
    # 3. Comprehensive Statistical Evaluation
    # Matching paper: 10 independent runs, stratified 5-fold CV, 95% CI
    print(f"\n⏱️  This will take approximately 30-90 minutes (CPU) or 15-45 minutes (GPU)")
    user_continue = input("Continue? (y/n): ").strip().lower()
    
    if user_continue != 'y':
        print("Exiting. You can modify n_runs and n_folds in main.py for faster testing.")
        return
    
    start_time = time.time()
    
    try:
        results = evaluate_with_cv(
            X, y,
            qsvm_template,
            n_runs=10,  # Paper: 10 independent runs (reduce to 3 for testing)
            n_folds=5,  # Paper: stratified 5-fold CV (reduce to 3 for testing)
            random_seed=42  # Paper: fixed random seed 42
        )
        
        total_time = time.time() - start_time
        
        # 4. Print Results
        print_results(results, resource_info)
        
        # 5. Summary
        print(f"{'='*70}")
        print(f"⏱️  Total execution time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
        print(f"{'='*70}")
        
        # Performance summary
        if 'qsvm' in results and 'svm' in results:
            qsvm_acc = results['qsvm']['accuracy'][0]
            svm_acc = results['svm']['accuracy'][0]
            improvement = (qsvm_acc - svm_acc) * 100
            
            print(f"\n📈 Performance Summary:")
            print(f"  QSVM Accuracy: {qsvm_acc*100:.2f}%")
            print(f"  Classical SVM Accuracy: {svm_acc*100:.2f}%")
            print(f"  Improvement: {improvement:+.2f} percentage points")
            
            if 'mcnemar_qsvm_vs_svm' in results:
                p_val = results['mcnemar_qsvm_vs_svm']['p_value']
                if p_val < 0.05:
                    print(f"  ✓ Statistically significant (p={p_val:.4f} < 0.05)")
                else:
                    print(f"  ✗ Not statistically significant (p={p_val:.4f} ≥ 0.05)")
        
    except Exception as e:
        print(f"❌ Error in evaluation: {e}")
        import traceback
        traceback.print_exc()
        return

if __name__ == "__main__":
    main()