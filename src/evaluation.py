"""
Statistical evaluation module matching conference paper methodology.
Implements 10 independent runs, stratified 5-fold CV, 95% CI, and McNemar's test.
"""
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from scipy import stats
from scipy.stats import chi2
import warnings
warnings.filterwarnings('ignore')

def compute_confidence_interval(data, confidence=0.95):
    """Compute mean and confidence interval."""
    mean = np.mean(data)
    sem = stats.sem(data)  # Standard error of the mean
    h = sem * stats.t.ppf((1 + confidence) / 2, len(data) - 1)  # t-statistic
    return mean, mean - h, mean + h

def mcnemar_test(y_true, y_pred1, y_pred2):
    """
    McNemar's test for paired nominal data.
    Tests if two classifiers have significantly different error rates.
    """
    # Create contingency table
    both_correct = np.sum((y_pred1 == y_true) & (y_pred2 == y_true))
    both_wrong = np.sum((y_pred1 != y_true) & (y_pred2 != y_true))
    only_first_correct = np.sum((y_pred1 == y_true) & (y_pred2 != y_true))
    only_second_correct = np.sum((y_pred1 != y_true) & (y_pred2 == y_true))
    
    # McNemar's test statistic (with continuity correction)
    b = only_first_correct
    c = only_second_correct
    
    if b + c == 0:
        return 0.0, 1.0  # No disagreement, p-value = 1
    
    # Chi-square statistic with continuity correction
    chi2_stat = ((abs(b - c) - 1) ** 2) / (b + c)
    p_value = 1 - chi2.cdf(chi2_stat, df=1)
    
    return chi2_stat, p_value

class ClassicalBaselines:
    """Classical baseline models with grid search tuning."""
    
    def __init__(self):
        self.models = {}
        self.best_params = {}
    
    def _tune_svm(self, X_train, y_train):
        """Grid search for SVM with RBF kernel."""
        from sklearn.model_selection import GridSearchCV
        
        param_grid = {'C': [0.1, 1, 10, 100], 'gamma': ['scale', 'auto']}
        svm = SVC(kernel='rbf', class_weight='balanced', random_state=42)
        grid_search = GridSearchCV(svm, param_grid, cv=3, scoring='accuracy', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        return grid_search.best_estimator_, grid_search.best_params_
    
    def _tune_random_forest(self, X_train, y_train):
        """Grid search for Random Forest."""
        from sklearn.model_selection import GridSearchCV
        
        param_grid = {
            'n_estimators': [50, 100],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5]
        }
        rf = RandomForestClassifier(class_weight='balanced', random_state=42)
        grid_search = GridSearchCV(rf, param_grid, cv=3, scoring='accuracy', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        return grid_search.best_estimator_, grid_search.best_params_
    
    def fit_predict(self, X_train, y_train, X_test, y_test, model_type='svm'):
        """
        Fit and predict with classical baseline.
        
        Args:
            model_type: 'svm', 'rf', or 'lstm'
        """
        if model_type == 'svm':
            model, params = self._tune_svm(X_train, y_train)
            self.best_params['svm'] = params
            y_pred = model.predict(X_test)
            return y_pred, model
        
        elif model_type == 'rf':
            model, params = self._tune_random_forest(X_train, y_train)
            self.best_params['rf'] = params
            y_pred = model.predict(X_test)
            return y_pred, model
        
        elif model_type == 'lstm':
            # Simplified LSTM (2 hidden layers, 64 units each as per paper)
            # For time series, we'd need sequence data, but for compatibility
            # we'll use a simple neural network instead
            from sklearn.neural_network import MLPClassifier
            model = MLPClassifier(
                hidden_layer_sizes=(64, 64),
                max_iter=200,
                random_state=42,
                early_stopping=True
            )
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            return y_pred, model
        
        else:
            raise ValueError(f"Unknown model type: {model_type}")

def evaluate_with_cv(X, y, qsvm_model, n_runs=10, n_folds=5, random_seed=42):
    """
    Comprehensive evaluation matching paper methodology:
    - 10 independent runs
    - Stratified 5-fold cross-validation
    - 95% confidence intervals
    - Comparison with classical baselines
    
    Returns:
        Dictionary with all results and statistics
    """
    print(f"\n{'='*70}")
    print(f"STATISTICAL VALIDATION (Matching Conference Paper)")
    print(f"{'='*70}")
    print(f"Independent Runs: {n_runs}")
    print(f"Cross-Validation: Stratified {n_folds}-fold")
    print(f"Random Seed: {random_seed}")
    print(f"{'='*70}\n")
    
    # Storage for all runs
    qsvm_accuracies = []
    qsvm_precisions = []
    qsvm_recalls = []
    qsvm_f1s = []
    
    svm_accuracies = []
    rf_accuracies = []
    lstm_accuracies = []
    
    all_predictions = {'qsvm': [], 'svm': [], 'rf': [], 'lstm': []}
    all_true_labels = []
    
    baselines = ClassicalBaselines()
    
    for run in range(n_runs):
        print(f"\n--- Run {run + 1}/{n_runs} ---")
        run_seed = random_seed + run
        
        # Stratified K-Fold
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=run_seed)
        
        fold_qsvm_acc = []
        fold_qsvm_prec = []
        fold_qsvm_rec = []
        fold_qsvm_f1 = []
        
        fold_svm_acc = []
        fold_rf_acc = []
        fold_lstm_acc = []
        
        fold_predictions = {'qsvm': [], 'svm': [], 'rf': [], 'lstm': []}
        fold_true = []
        
        for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
            print(f"  Fold {fold+1}/{n_folds}...", end=" ", flush=True)
            
            X_train_fold, X_test_fold = X[train_idx], X[test_idx]
            y_train_fold, y_test_fold = y[train_idx], y[test_idx]
            
            # Limit training size for quantum (as per paper methodology)
            max_train = min(300, len(X_train_fold))
            X_train_sub = X_train_fold[:max_train]
            y_train_sub = y_train_fold[:max_train]
            
            # QSVM
            try:
                # Import QSVM
                from qsvm import HybridQSVM
                
                # Create new QSVM instance for this fold
                qsvm = HybridQSVM(
                    n_qubits=qsvm_model.n_qubits, 
                    max_iter=qsvm_model.max_iter,
                    use_noise=qsvm_model.use_noise,
                    shots=qsvm_model.shots
                )
                qsvm.fit(X_train_sub, y_train_sub)
                y_pred_qsvm = qsvm.predict(X_test_fold, X_train_sub)
                
                acc_qsvm = accuracy_score(y_test_fold, y_pred_qsvm)
                prec_qsvm = precision_score(y_test_fold, y_pred_qsvm, average='weighted', zero_division=0)
                rec_qsvm = recall_score(y_test_fold, y_pred_qsvm, average='weighted', zero_division=0)
                f1_qsvm = f1_score(y_test_fold, y_pred_qsvm, average='weighted', zero_division=0)
                
                fold_qsvm_acc.append(acc_qsvm)
                fold_qsvm_prec.append(prec_qsvm)
                fold_qsvm_rec.append(rec_qsvm)
                fold_qsvm_f1.append(f1_qsvm)
                
                fold_predictions['qsvm'].extend(y_pred_qsvm)
                fold_true.extend(y_test_fold)
                
                print(f"QSVM: {acc_qsvm:.3f}", end=" | ", flush=True)
            except Exception as e:
                print(f"QSVM Error: {str(e)[:30]}", end=" | ", flush=True)
                continue
            
            # Classical Baselines
            try:
                # SVM
                y_pred_svm, _ = baselines.fit_predict(X_train_sub, y_train_sub, 
                                                      X_test_fold, y_test_fold, 'svm')
                acc_svm = accuracy_score(y_test_fold, y_pred_svm)
                fold_svm_acc.append(acc_svm)
                fold_predictions['svm'].extend(y_pred_svm)
                print(f"SVM: {acc_svm:.3f}", end=" | ", flush=True)
                
                # Random Forest
                y_pred_rf, _ = baselines.fit_predict(X_train_sub, y_train_sub, 
                                                     X_test_fold, y_test_fold, 'rf')
                acc_rf = accuracy_score(y_test_fold, y_pred_rf)
                fold_rf_acc.append(acc_rf)
                fold_predictions['rf'].extend(y_pred_rf)
                print(f"RF: {acc_rf:.3f}", end=" | ", flush=True)
                
                # LSTM (simplified as MLP)
                y_pred_lstm, _ = baselines.fit_predict(X_train_sub, y_train_sub, 
                                                      X_test_fold, y_test_fold, 'lstm')
                acc_lstm = accuracy_score(y_test_fold, y_pred_lstm)
                fold_lstm_acc.append(acc_lstm)
                fold_predictions['lstm'].extend(y_pred_lstm)
                print(f"LSTM: {acc_lstm:.3f}")
            except Exception as e:
                print(f"Baseline Error: {str(e)[:30]}")
                continue
        
        # Average over folds for this run
        if fold_qsvm_acc:
            qsvm_accuracies.append(np.mean(fold_qsvm_acc))
            qsvm_precisions.append(np.mean(fold_qsvm_prec))
            qsvm_recalls.append(np.mean(fold_qsvm_rec))
            qsvm_f1s.append(np.mean(fold_qsvm_f1))
        
        if fold_svm_acc:
            svm_accuracies.append(np.mean(fold_svm_acc))
        if fold_rf_acc:
            rf_accuracies.append(np.mean(fold_rf_acc))
        if fold_lstm_acc:
            lstm_accuracies.append(np.mean(fold_lstm_acc))
        
        # Store predictions for McNemar test
        if fold_predictions['qsvm'] and fold_predictions['svm']:
            all_predictions['qsvm'].extend(fold_predictions['qsvm'])
            all_predictions['svm'].extend(fold_predictions['svm'])
            all_predictions['rf'].extend(fold_predictions['rf'])
            all_predictions['lstm'].extend(fold_predictions['lstm'])
            all_true_labels.extend(fold_true)
    
    # Compute statistics
    results = {}
    
    # QSVM results with 95% CI
    if qsvm_accuracies:
        results['qsvm'] = {
            'accuracy': compute_confidence_interval(qsvm_accuracies),
            'precision': compute_confidence_interval(qsvm_precisions),
            'recall': compute_confidence_interval(qsvm_recalls),
            'f1': compute_confidence_interval(qsvm_f1s),
            'raw_accuracies': qsvm_accuracies
        }
    
    # Baseline results
    if svm_accuracies:
        results['svm'] = {
            'accuracy': compute_confidence_interval(svm_accuracies),
            'raw_accuracies': svm_accuracies
        }
    if rf_accuracies:
        results['rf'] = {
            'accuracy': compute_confidence_interval(rf_accuracies),
            'raw_accuracies': rf_accuracies
        }
    if lstm_accuracies:
        results['lstm'] = {
            'accuracy': compute_confidence_interval(lstm_accuracies),
            'raw_accuracies': lstm_accuracies
        }
    
    # McNemar's test (QSVM vs SVM)
    if all_predictions['qsvm'] and all_predictions['svm'] and all_true_labels:
        chi2_stat, p_value = mcnemar_test(
            np.array(all_true_labels),
            np.array(all_predictions['qsvm']),
            np.array(all_predictions['svm'])
        )
        results['mcnemar_qsvm_vs_svm'] = {'chi2': chi2_stat, 'p_value': p_value}
    
    return results

def print_results(results, resource_info=None):
    """Print formatted results matching paper style."""
    print(f"\n{'='*70}")
    print("EXPERIMENTAL RESULTS (Mean ± 95% Confidence Interval)")
    print(f"{'='*70}\n")
    
    # QSVM Results
    if 'qsvm' in results:
        qsvm = results['qsvm']
        acc_mean, acc_low, acc_high = qsvm['accuracy']
        prec_mean, prec_low, prec_high = qsvm['precision']
        rec_mean, rec_low, rec_high = qsvm['recall']
        f1_mean, f1_low, f1_high = qsvm['f1']
        
        print("📊 Quantum-Enhanced SVM (QSVM):")
        print(f"  Accuracy:  {acc_mean:.4f} ± {acc_mean - acc_low:.4f} ({acc_mean*100:.2f}%)")
        print(f"  Precision: {prec_mean:.4f} ± {prec_mean - prec_low:.4f} ({prec_mean*100:.2f}%)")
        print(f"  Recall:    {rec_mean:.4f} ± {rec_mean - rec_low:.4f} ({rec_mean*100:.2f}%)")
        print(f"  F1-Score:  {f1_mean:.4f} ± {f1_mean - f1_low:.4f} ({f1_mean*100:.2f}%)")
        print()
    
    # Baseline Results
    if 'svm' in results:
        svm = results['svm']
        acc_mean, acc_low, acc_high = svm['accuracy']
        print("📊 Classical SVM (RBF Kernel):")
        print(f"  Accuracy:  {acc_mean:.4f} ± {acc_mean - acc_low:.4f} ({acc_mean*100:.2f}%)")
        print()
    
    if 'rf' in results:
        rf = results['rf']
        acc_mean, acc_low, acc_high = rf['accuracy']
        print("📊 Random Forest:")
        print(f"  Accuracy:  {acc_mean:.4f} ± {acc_mean - acc_low:.4f} ({acc_mean*100:.2f}%)")
        print()
    
    if 'lstm' in results:
        lstm = results['lstm']
        acc_mean, acc_low, acc_high = lstm['accuracy']
        print("📊 LSTM (MLP):")
        print(f"  Accuracy:  {acc_mean:.4f} ± {acc_mean - acc_low:.4f} ({acc_mean*100:.2f}%)")
        print()
    
    # Performance Advantage
    if 'qsvm' in results and 'svm' in results:
        qsvm_acc = results['qsvm']['accuracy'][0]
        svm_acc = results['svm']['accuracy'][0]
        advantage = (qsvm_acc - svm_acc) * 100
        print(f"📈 QSVM Advantage over Classical SVM: {advantage:+.2f} percentage points")
        print()
    
    # McNemar's Test
    if 'mcnemar_qsvm_vs_svm' in results:
        mcnemar = results['mcnemar_qsvm_vs_svm']
        print("📊 McNemar's Test (QSVM vs SVM):")
        print(f"  Chi-square statistic: {mcnemar['chi2']:.4f}")
        print(f"  p-value: {mcnemar['p_value']:.4f}")
        if mcnemar['p_value'] < 0.05:
            print("  ✓ Statistically significant difference (p < 0.05)")
        else:
            print("  ✗ No statistically significant difference (p ≥ 0.05)")
        print()
    
    # Resource Analysis
    if resource_info:
        print("🔧 Resource Analysis:")
        print(f"  Qubits: {resource_info['qubits']}")
        print(f"  Circuit Depth: {resource_info['circuit_depth']}")
        print(f"  Two-qubit Gates: {resource_info['two_qubit_gates']}")
        print(f"  Shots: {resource_info['shots']}")
        print(f"  Feature Map Reps: {resource_info['feature_map_reps']}")
        print(f"  Ansatz Reps: {resource_info['ansatz_reps']}")
        print(f"  Entanglement: {resource_info['entanglement']}")
        print()