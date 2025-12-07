"""
Environment checker for QSVM project (Fixed version)
Run this before main.py to verify all dependencies
"""
import sys
import importlib.util

def check_python_version():
    """Check Python version"""
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8 or higher required")
        return False
    if version.major == 3 and version.minor > 11:
        print("⚠️  Python 3.12+ may have compatibility issues. Python 3.8-3.11 recommended.")
    else:
        print("✓ Python version OK")
    return True

def check_import_advanced(module_name, package_name):
    """Check if a module can be imported with better detection"""
    try:
        # Try direct import first
        spec = importlib.util.find_spec(module_name)
        if spec is not None:
            # Actually import to verify it works
            __import__(module_name)
            return True, None
        return False, "Module not found"
    except Exception as e:
        return False, str(e)

def check_imports():
    """Check all required imports"""
    imports = {
        'numpy': 'NumPy',
        'pandas': 'Pandas',
        'scipy': 'SciPy',
        'sklearn': 'scikit-learn',
        'qiskit': 'Qiskit',
        'qiskit_aer': 'Qiskit Aer',
        'qiskit_machine_learning': 'Qiskit Machine Learning',
        'qiskit_algorithms': 'Qiskit Algorithms',
        'yfinance': 'yfinance'
    }
    
    all_ok = True
    for module, name in imports.items():
        success, error = check_import_advanced(module, name)
        if success:
            print(f"✓ {name}")
        else:
            print(f"❌ {name} - ERROR: {error}")
            all_ok = False
    
    return all_ok

def check_gpu():
    """Check GPU availability"""
    try:
        from qiskit_aer import AerSimulator
        try:
            backend = AerSimulator(method='statevector', device='GPU')
            print("✓ GPU acceleration AVAILABLE")
            return True
        except Exception as e:
            error_msg = str(e).lower()
            if 'gpu' in error_msg or 'cuda' in error_msg:
                print(f"⚠️  GPU acceleration NOT available (CUDA/GPU drivers issue)")
                print(f"   Reason: {str(e)[:150]}")
            else:
                print(f"⚠️  GPU acceleration NOT available (will use CPU)")
            return False
    except ImportError as e:
        print(f"❌ Cannot check GPU (Qiskit Aer import error: {e})")
        return False

def check_versions():
    """Check library versions"""
    print("\nInstalled Versions:")
    
    modules_to_check = [
        ('qiskit', 'Qiskit'),
        ('qiskit_aer', 'Qiskit Aer'),
        ('qiskit_machine_learning', 'Qiskit ML'),
        ('qiskit_algorithms', 'Qiskit Algorithms'),
        ('sklearn', 'scikit-learn'),
        ('numpy', 'NumPy'),
        ('pandas', 'Pandas'),
        ('scipy', 'SciPy')
    ]
    
    for module_name, display_name in modules_to_check:
        try:
            module = __import__(module_name)
            version = getattr(module, '__version__', 'unknown')
            print(f"  {display_name}: {version}")
        except ImportError:
            print(f"  {display_name}: NOT INSTALLED")

def test_critical_imports():
    """Test critical Qiskit imports that the project needs"""
    print("\nTesting critical Qiskit components...")
    critical_tests = []
    
    # Test 1: ZZFeatureMap
    try:
        from qiskit.circuit.library import ZZFeatureMap
        print("✓ ZZFeatureMap import")
        critical_tests.append(True)
    except ImportError:
        try:
            from qiskit.circuit.library.data_preparation import ZZFeatureMap
            print("✓ ZZFeatureMap import (legacy path)")
            critical_tests.append(True)
        except ImportError as e:
            print(f"❌ ZZFeatureMap import failed: {e}")
            critical_tests.append(False)
    
    # Test 2: RealAmplitudes
    try:
        from qiskit.circuit.library import RealAmplitudes
        print("✓ RealAmplitudes import")
        critical_tests.append(True)
    except ImportError:
        try:
            from qiskit.circuit.library.n_local import RealAmplitudes
            print("✓ RealAmplitudes import (legacy path)")
            critical_tests.append(True)
        except ImportError as e:
            print(f"❌ RealAmplitudes import failed: {e}")
            critical_tests.append(False)
    
    # Test 3: AerSimulator
    try:
        from qiskit_aer import AerSimulator
        backend = AerSimulator(method='statevector')
        print("✓ AerSimulator creation")
        critical_tests.append(True)
    except Exception as e:
        print(f"❌ AerSimulator failed: {e}")
        critical_tests.append(False)
    
    # Test 4: Sampler
    try:
        from qiskit.primitives import Sampler
        print("✓ Sampler import (qiskit.primitives)")
        critical_tests.append(True)
    except ImportError:
        try:
            from qiskit_aer.primitives import Sampler
            print("✓ Sampler import (qiskit_aer.primitives)")
            critical_tests.append(True)
        except ImportError as e:
            print(f"❌ Sampler import failed: {e}")
            critical_tests.append(False)
    
    # Test 5: Quantum Kernel
    try:
        from qiskit_machine_learning.kernels import TrainableFidelityQuantumKernel
        print("✓ TrainableFidelityQuantumKernel import")
        critical_tests.append(True)
    except ImportError as e:
        print(f"❌ TrainableFidelityQuantumKernel failed: {e}")
        critical_tests.append(False)
    
    # Test 6: COBYLA Optimizer
    try:
        from qiskit_algorithms.optimizers import COBYLA
        print("✓ COBYLA optimizer import")
        critical_tests.append(True)
    except ImportError:
        try:
            from qiskit.algorithms.optimizers import COBYLA
            print("✓ COBYLA optimizer import (legacy path)")
            critical_tests.append(True)
        except ImportError as e:
            print(f"❌ COBYLA optimizer failed: {e}")
            critical_tests.append(False)
    
    return all(critical_tests)

def print_sys_path():
    """Print Python path for debugging"""
    print("\nPython sys.path (for debugging):")
    for i, path in enumerate(sys.path[:5], 1):
        print(f"  {i}. {path}")
    if len(sys.path) > 5:
        print(f"  ... and {len(sys.path) - 5} more paths")

def main():
    print("="*70)
    print("QSVM Environment Check (Enhanced)")
    print("="*70)
    
    print("\n1. Checking Python version...")
    py_ok = check_python_version()
    
    print("\n2. Checking required packages...")
    imports_ok = check_imports()
    
    print("\n3. Checking GPU support...")
    gpu_ok = check_gpu()
    
    check_versions()
    
    print("\n4. Testing critical Qiskit imports...")
    critical_ok = test_critical_imports()
    
    # Debug info
    if not imports_ok or not critical_ok:
        print_sys_path()
    
    print("\n" + "="*70)
    if py_ok and imports_ok and critical_ok:
        print("✓ Environment check PASSED")
        print("\n🚀 You can now run: python main.py")
        if not gpu_ok:
            print("\n📝 Note: Running on CPU (slower but functional)")
            print("   For GPU acceleration:")
            print("   1. Install CUDA toolkit: https://developer.nvidia.com/cuda-downloads")
            print("   2. Install: pip install qiskit-aer-gpu")
    else:
        print("❌ Environment check FAILED")
        print("\n🔧 Troubleshooting steps:")
        
        if not imports_ok:
            print("\n1. Verify virtual environment is activated:")
            print("   source qsvm_env/bin/activate  # Linux/Mac")
            print("   qsvm_env\\Scripts\\activate     # Windows")
            
            print("\n2. Reinstall packages:")
            print("   pip install --force-reinstall -r requirements.txt")
            
            print("\n3. Try installing individually:")
            print("   pip install qiskit==0.45.0")
            print("   pip install qiskit-aer==0.13.0")
            print("   pip install qiskit-machine-learning==0.7.0")
            print("   pip install qiskit-algorithms==0.3.0")
        
        if not critical_ok:
            print("\n4. Critical import test failed.")
            print("   This usually means package versions are incompatible.")
            print("   Try creating a fresh virtual environment:")
            print("   python -m venv qsvm_env_new")
            print("   source qsvm_env_new/bin/activate")
            print("   pip install -r requirements.txt")
    
    print("="*70)

if __name__ == "__main__":
    main()