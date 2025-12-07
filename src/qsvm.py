"""
Quantum-Enhanced Support Vector Machine
Corrected implementation with GPU acceleration support
"""
import numpy as np
from sklearn.svm import SVC
import warnings
warnings.filterwarnings('ignore')

# Handle imports with fallbacks for different Qiskit versions
try:
    from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
except ImportError:
    try:
        from qiskit.circuit.library.data_preparation import ZZFeatureMap
        from qiskit.circuit.library.n_local import RealAmplitudes
    except ImportError:
        raise ImportError(
            "Cannot import ZZFeatureMap or RealAmplitudes. "
            "Please ensure qiskit is properly installed: pip install qiskit==0.45.0"
        )

try:
    from qiskit_machine_learning.kernels import TrainableFidelityQuantumKernel
    from qiskit_machine_learning.kernels.algorithms import QuantumKernelTrainer
except ImportError:
    raise ImportError(
        "Cannot import qiskit_machine_learning. "
        "Please install: pip install qiskit-machine-learning"
    )

try:
    from qiskit_algorithms.optimizers import COBYLA
    from qiskit_algorithms.state_fidelities import ComputeUncompute
except ImportError:
    try:
        from qiskit.algorithms.optimizers import COBYLA
        from qiskit.algorithms.state_fidelities import ComputeUncompute
    except ImportError:
        raise ImportError(
            "Cannot import qiskit_algorithms. "
            "Please install: pip install qiskit-algorithms"
        )

try:
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel
except ImportError:
    raise ImportError(
        "Cannot import qiskit_aer. "
        "Please install: pip install qiskit-aer-gpu (for GPU) or qiskit-aer (for CPU)"
    )

# Handle Sampler import
try:
    from qiskit.primitives import Sampler
except ImportError:
    try:
        from qiskit_aer.primitives import Sampler
    except ImportError:
        raise ImportError(
            "Could not import Sampler. Please ensure qiskit-aer is installed."
        )

# Try to import FakeLima for noise model
try:
    from qiskit.providers.fake_provider import FakeLima
except ImportError:
    try:
        from qiskit_ibm_runtime.fake_provider import FakeLima
    except ImportError:
        FakeLima = None
        print("Warning: FakeLima not available. NISQ noise simulation disabled.")


def make_aer_backend(shots, use_noise=False):
    """
    Create AerSimulator backend with GPU support if available.
    
    Args:
        shots: Number of measurement shots
        use_noise: Whether to use NISQ noise model
        
    Returns:
        AerSimulator backend
    """
    # Try GPU-enabled backend first
    try:
        # Check if GPU is available
        backend = AerSimulator(method='statevector', device='GPU', shots=shots)
        print("✓ AerSimulator created with GPU acceleration (method=statevector)")
        return backend
    except Exception as e:
        print(f"GPU statevector not available: {e}")
    
    # Try CPU statevector (fastest for small circuits without noise)
    try:
        if not use_noise:
            backend = AerSimulator(method='statevector', shots=shots)
            print("✓ AerSimulator created (method=statevector, CPU)")
            return backend
    except Exception as e:
        print(f"CPU statevector failed: {e}")
    
    # Fallback to automatic method
    try:
        backend = AerSimulator(method='automatic', shots=shots)
        print("✓ AerSimulator created (method=automatic)")
        return backend
    except Exception as e:
        print(f"Automatic method failed: {e}")
        raise RuntimeError("Failed to create AerSimulator backend")


class HybridQSVM:
    def __init__(self, n_qubits=8, max_iter=200, use_noise=False, shots=1024):
        """
        Quantum-Enhanced Support Vector Machine matching conference paper configuration.
        
        Args:
            n_qubits: Number of qubits (default 8)
            max_iter: Maximum optimizer iterations (default 200, matching paper)
            use_noise: Whether to use NISQ noise model (default False)
            shots: Number of measurement shots (default 1024, paper uses 1024-8192)
        """
        self.n_qubits = n_qubits
        self.max_iter = max_iter
        self.shots = shots
        self.use_noise = use_noise
        
        print(f"\n🔧 Initializing QSVM with {n_qubits} qubits...")
        
        # Match paper configuration: ZZFeatureMap with reps=2, linear nearest-neighbor entanglement
        self.feature_map = ZZFeatureMap(
            feature_dimension=n_qubits, 
            reps=2,  # Paper: reps=2
            entanglement='linear'  # Paper: linear nearest-neighbor entanglement
        )
        
        # Match paper: RealAmplitudes with reps=3, linear nearest-neighbor entanglement
        self.ansatz = RealAmplitudes(
            num_qubits=n_qubits, 
            reps=3,  # Paper: reps=3
            entanglement='linear'  # Paper: linear nearest-neighbor entanglement
        )
        
        # Compose feature map and ansatz
        self.qc = self.feature_map.compose(self.ansatz)
        
        # Setup backend with GPU support
        backend = make_aer_backend(shots, use_noise)
        
        # Apply noise model if requested
        if use_noise and FakeLima is not None:
            try:
                print("⚠️  Applying NISQ noise model (IBMQ Lima-based)...")
                fake_device = FakeLima()
                noise_model = NoiseModel.from_backend(fake_device)
                backend = AerSimulator(method='automatic', noise_model=noise_model, shots=shots)
                print("✓ Noise model applied")
            except Exception as e:
                print(f"⚠️  Could not apply noise model: {e}")
                print("   Continuing with noiseless simulation...")
        
        # Create sampler
        try:
            sampler = Sampler(backend=backend)
        except (TypeError, ValueError):
            # Fallback for older Qiskit versions
            sampler = Sampler()
            if hasattr(sampler, 'backend'):
                sampler.backend = backend
        
        # Create fidelity object
        fidelity = ComputeUncompute(sampler=sampler)
        
        # Paper: COBYLA optimizer with max 200 iterations
        self.optimizer = COBYLA(maxiter=max_iter)
        
        # Create trainable quantum kernel
        self.kernel = TrainableFidelityQuantumKernel(
            feature_map=self.qc, 
            training_parameters=self.ansatz.parameters,
            fidelity=fidelity
        )
        
        # Create quantum kernel trainer
        self.trainer = QuantumKernelTrainer(
            quantum_kernel=self.kernel, 
            loss="svc_loss", 
            optimizer=self.optimizer,
            initial_point=[0.1] * len(self.ansatz.parameters)
        )
        
        # Classical SVM with precomputed kernel
        self.svc = SVC(
            kernel='precomputed',
            C=1.0,
            class_weight='balanced'
        )
        
        # Store for resource analysis
        self.circuit_depth = self.qc.depth()
        self.num_two_qubit_gates = sum(1 for inst in self.qc.data if len(inst.qubits) == 2)
        
        print(f"✓ QSVM initialized successfully")
        print(f"  Circuit depth: {self.circuit_depth}")
        print(f"  Two-qubit gates: {self.num_two_qubit_gates}")

    def fit(self, X_train, y_train):
        """
        Train the QSVM model.
        
        Args:
            X_train: Training features (n_samples, n_features)
            y_train: Training labels (n_samples,)
        """
        print(f"\n🔄 Training Quantum Kernel (n={len(X_train)} samples)...")
        
        # Train the kernel parameters
        results = self.trainer.fit(X_train, y_train)
        print(f"✓ Kernel Training Complete")
        
        # Assign optimal parameters to the kernel
        self.kernel.assign_training_parameters(results.optimal_point)
        
        # Compute Kernel Matrix for Training
        print("🔄 Computing Training Kernel Matrix...")
        K_train = self.kernel.evaluate(X_train)
        
        # Train Classical SVM
        print("🔄 Training Classical SVM on Quantum Kernel...")
        self.svc.fit(K_train, y_train)
        print("✓ Training Complete")
        
    def predict(self, X_test, X_train):
        """
        Make predictions on test data.
        
        Args:
            X_test: Test features (n_samples, n_features)
            X_train: Training features (needed for kernel computation)
            
        Returns:
            predictions: Predicted labels
        """
        # Compute Kernel Matrix between Test and Train
        K_test = self.kernel.evaluate(X_test, X_train)
        return self.svc.predict(K_test)

    def score(self, X_test, y_test, X_train):
        """
        Compute accuracy on test data.
        
        Args:
            X_test: Test features
            y_test: Test labels
            X_train: Training features
            
        Returns:
            accuracy: Classification accuracy
        """
        K_test = self.kernel.evaluate(X_test, X_train)
        return self.svc.score(K_test, y_test)
    
    def get_resource_info(self):
        """Return resource analysis information matching paper requirements."""
        return {
            'qubits': self.n_qubits,
            'circuit_depth': self.circuit_depth,
            'two_qubit_gates': self.num_two_qubit_gates,
            'shots': self.shots,
            'feature_map_reps': 2,
            'ansatz_reps': 3,
            'entanglement': 'linear'
        }