#!/usr/bin/env python3
"""
Quick test to verify Qiskit installation
"""

print("Testing Qiskit imports...")
print("-" * 50)

try:
    import qiskit
    print(f"✓ Qiskit {qiskit.__version__}")
except ImportError as e:
    print(f"❌ Qiskit import failed: {e}")
    exit(1)

try:
    import qiskit_aer
    print(f"✓ Qiskit Aer {qiskit_aer.__version__}")
except ImportError as e:
    print(f"❌ Qiskit Aer import failed: {e}")
    exit(1)

try:
    import qiskit_machine_learning
    print(f"✓ Qiskit ML {qiskit_machine_learning.__version__}")
except ImportError as e:
    print(f"❌ Qiskit ML import failed: {e}")
    exit(1)

try:
    import qiskit_algorithms
    print(f"✓ Qiskit Algorithms {qiskit_algorithms.__version__}")
except ImportError as e:
    print(f"❌ Qiskit Algorithms import failed: {e}")
    exit(1)

print("-" * 50)
print("Testing critical components...")
print("-" * 50)

try:
    from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
    print("✓ ZZFeatureMap and RealAmplitudes")
except ImportError as e:
    print(f"❌ Feature map import failed: {e}")
    exit(1)

try:
    from qiskit_aer import AerSimulator
    backend = AerSimulator(method='statevector')
    print("✓ AerSimulator created")
except Exception as e:
    print(f"❌ AerSimulator failed: {e}")
    exit(1)

try:
    from qiskit_machine_learning.kernels import TrainableFidelityQuantumKernel
    print("✓ TrainableFidelityQuantumKernel")
except ImportError as e:
    print(f"❌ Quantum kernel import failed: {e}")
    exit(1)

try:
    from qiskit_algorithms.optimizers import COBYLA
    print("✓ COBYLA optimizer")
except ImportError as e:
    print(f"❌ Optimizer import failed: {e}")
    exit(1)

print("-" * 50)
print("✓ ALL TESTS PASSED!")
print("\nYour environment is ready. You can run:")
print("  python main.py")