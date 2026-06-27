from dataclasses import dataclass

import numpy as np


@dataclass
class LinearDynamicsFit:
    transition: np.ndarray
    ridge: float


def fit_ridge_dynamics(Z: np.ndarray, ridge: float = 1e-3) -> LinearDynamicsFit:
    """
    Fit the paper's ridge-regularized latent linear operator:
        A* = Z_+ Z_-^T (Z_- Z_-^T + nu I)^-1

    Parameters
    ----------
    Z : np.ndarray
        Matrix of latent states with shape [m, T]
    ridge : float
        Regularization strength.
    """
    if Z.ndim != 2 or Z.shape[1] < 2:
        raise ValueError("Z must have shape [m, T] with T >= 2.")
    z_minus = Z[:, :-1]
    z_plus = Z[:, 1:]
    gram = z_minus @ z_minus.T + ridge * np.eye(z_minus.shape[0])
    transition = (z_plus @ z_minus.T) @ np.linalg.inv(gram)
    return LinearDynamicsFit(transition=transition, ridge=ridge)
