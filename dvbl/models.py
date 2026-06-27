from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class DVBLHistoryRow:
    iteration: int
    train_recon_mse: float
    train_objective: float
    train_exact_zero_fraction: float
    val_recon_mse: Optional[float]


class DVBL:
    """
    Concrete sparse DVBL implementation.

    Objective:
        min_{Phi, A} ||X - Phi A||_F^2 + lambda ||A||_1 + mu ||Phi||_F^2

    with alternating optimization:
      1) infer sparse codes A by ISTA
      2) update basis Phi by ridge-style least squares
      3) normalize basis columns
    """

    def __init__(
        self,
        n_atoms: int = 96,
        lambda_l1: float = 0.03,
        mu_l2: float = 1e-3,
        max_iter: int = 25,
        ista_steps: int = 80,
        tol: float = 1e-7,
        seed: int = 42,
    ) -> None:
        self.n_atoms = int(n_atoms)
        self.lambda_l1 = float(lambda_l1)
        self.mu_l2 = float(mu_l2)
        self.max_iter = int(max_iter)
        self.ista_steps = int(ista_steps)
        self.tol = float(tol)
        self.seed = int(seed)

        self.phi_: Optional[np.ndarray] = None
        self.history_: list[DVBLHistoryRow] = []

    @staticmethod
    def _soft_threshold(x: np.ndarray, threshold: float) -> np.ndarray:
        return np.sign(x) * np.maximum(np.abs(x) - threshold, 0.0)

    def _init_basis(self, X: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        idx = rng.choice(X.shape[1], size=self.n_atoms, replace=True)
        phi = X[:, idx].copy()
        phi += 0.01 * rng.standard_normal(size=phi.shape)
        norms = np.linalg.norm(phi, axis=0, keepdims=True) + 1e-8
        return phi / norms

    def infer_codes(self, X: np.ndarray, phi: Optional[np.ndarray] = None) -> np.ndarray:
        if phi is None:
            if self.phi_ is None:
                raise RuntimeError("Model is not fitted yet.")
            phi = self.phi_

        m = phi.shape[1]
        n = X.shape[1]
        A = np.zeros((m, n), dtype=np.float64)

        lipschitz = np.linalg.norm(phi, 2) ** 2 + 1e-8
        step = 1.0 / lipschitz
        phi_t = phi.T

        for _ in range(self.ista_steps):
            grad = phi_t @ (phi @ A - X)
            A = self._soft_threshold(A - step * grad, self.lambda_l1 * step)
        return A

    def _objective(self, X: np.ndarray, phi: np.ndarray, A: np.ndarray) -> float:
        recon = np.sum((X - phi @ A) ** 2)
        sparse = self.lambda_l1 * np.sum(np.abs(A))
        basis_penalty = self.mu_l2 * np.sum(phi**2)
        return float(recon + sparse + basis_penalty)

    def fit(self, X: np.ndarray, X_val: Optional[np.ndarray] = None) -> "DVBL":
        phi = self._init_basis(X)
        self.history_ = []

        prev_obj = None
        for it in range(1, self.max_iter + 1):
            A = self.infer_codes(X, phi=phi)
            gram = A @ A.T + self.mu_l2 * np.eye(self.n_atoms)
            phi = (X @ A.T) @ np.linalg.inv(gram)
            phi = phi / (np.linalg.norm(phi, axis=0, keepdims=True) + 1e-8)

            train_recon = float(np.mean((X - phi @ A) ** 2))
            train_obj = self._objective(X, phi, A)
            zero_frac = float(np.mean(np.abs(A) <= 1e-6))
            val_recon = None
            if X_val is not None:
                A_val = self.infer_codes(X_val, phi=phi)
                val_recon = float(np.mean((X_val - phi @ A_val) ** 2))

            self.history_.append(
                DVBLHistoryRow(
                    iteration=it,
                    train_recon_mse=train_recon,
                    train_objective=train_obj,
                    train_exact_zero_fraction=zero_frac,
                    val_recon_mse=val_recon,
                )
            )

            if prev_obj is not None and abs(prev_obj - train_obj) / (1.0 + prev_obj) < self.tol:
                break
            prev_obj = train_obj

        self.phi_ = phi
        return self

    def reconstruct(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        A = self.infer_codes(X)
        X_hat = self.phi_ @ A
        return X_hat, A

    def get_history_dicts(self) -> list[dict]:
        return [
            {
                "iteration": row.iteration,
                "train_recon_mse": row.train_recon_mse,
                "train_objective": row.train_objective,
                "train_exact_zero_fraction": row.train_exact_zero_fraction,
                "val_recon_mse": row.val_recon_mse,
            }
            for row in self.history_
        ]
