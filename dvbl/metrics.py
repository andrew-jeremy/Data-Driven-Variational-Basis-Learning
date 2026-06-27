import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def reconstruction_mse(X: np.ndarray, X_hat: np.ndarray) -> float:
    return float(np.mean((X - X_hat) ** 2))


def active_fraction(A: np.ndarray, threshold: float = 1e-6) -> float:
    return float(np.mean(np.abs(A) > threshold))


def exact_zero_fraction(A: np.ndarray, threshold: float = 1e-6) -> float:
    return float(np.mean(np.abs(A) <= threshold))


def mean_mutual_coherence(phi: np.ndarray) -> float:
    gram = phi.T @ phi
    np.fill_diagonal(gram, 0.0)
    return float(np.mean(np.abs(gram)))


def max_mutual_coherence(phi: np.ndarray) -> float:
    gram = phi.T @ phi
    np.fill_diagonal(gram, 0.0)
    return float(np.max(np.abs(gram)))


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }
