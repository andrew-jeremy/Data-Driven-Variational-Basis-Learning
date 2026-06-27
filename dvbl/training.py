'''
run_digits_experiment loads digit splits, trains a DVBL model, saves training history and basis, 
evaluates reconstruction and linear-probe classification metrics on train/val/test splits, writes 
JSON/NPY outputs, and returns the metrics.

Andrew Kiruluta, UC Berkeley, April 2026.
'''
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from .datasets import load_digits_splits
from .metrics import (
    active_fraction,
    classification_metrics,
    exact_zero_fraction,
    max_mutual_coherence,
    mean_mutual_coherence,
    reconstruction_mse,
)
from .models import DVBL
from .utils import save_json


def run_digits_experiment(config: dict, output_dir: str | Path) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    seed = int(config["seed"])
    ds_cfg = config["dataset"]
    model_cfg = config["model"]
    eval_cfg = config["evaluation"]

    ds = load_digits_splits(
        train_fraction=float(ds_cfg["train_fraction"]),
        val_fraction=float(ds_cfg["val_fraction"]),
        seed=seed,
    )

    X_train = ds.X_train.T
    X_val = ds.X_val.T
    X_test = ds.X_test.T

    model = DVBL(
        n_atoms=int(model_cfg["n_atoms"]),
        lambda_l1=float(model_cfg["lambda_l1"]),
        mu_l2=float(model_cfg["mu_l2"]),
        max_iter=int(model_cfg["max_iter"]),
        ista_steps=int(model_cfg["ista_steps"]),
        tol=float(model_cfg["tol"]),
        seed=seed,
    )
    model.fit(X_train, X_val=X_val)

    history_path = output_dir / "digits_history.csv"
    with open(history_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "iteration",
                "train_recon_mse",
                "train_objective",
                "train_exact_zero_fraction",
                "val_recon_mse",
            ],
        )
        writer.writeheader()
        for row in model.get_history_dicts():
            writer.writerow(row)

    X_hat_train, A_train = model.reconstruct(X_train)
    X_hat_val, A_val = model.reconstruct(X_val)
    X_hat_test, A_test = model.reconstruct(X_test)

    clf = LogisticRegression(max_iter=int(eval_cfg["linear_probe_max_iter"]))
    clf.fit(A_train.T, ds.y_train)

    y_pred_train = clf.predict(A_train.T)
    y_pred_val = clf.predict(A_val.T)
    y_pred_test = clf.predict(A_test.T)

    metrics = {
        "dataset": {
            "name": "digits",
            "n_train": int(ds.X_train.shape[0]),
            "n_val": int(ds.X_val.shape[0]),
            "n_test": int(ds.X_test.shape[0]),
            "input_dim": int(ds.X_train.shape[1]),
            "n_classes": int(len(np.unique(ds.y_train))),
        },
        "config": config,
        "training": {
            "iterations_ran": len(model.history_),
            "final_train_objective": float(model.history_[-1].train_objective),
            "final_train_exact_zero_fraction": float(model.history_[-1].train_exact_zero_fraction),
        },
        "basis": {
            "mean_mutual_coherence": mean_mutual_coherence(model.phi_),
            "max_mutual_coherence": max_mutual_coherence(model.phi_),
        },
        "splits": {
            "train": {
                "reconstruction_mse": reconstruction_mse(X_train, X_hat_train),
                "linear_probe": classification_metrics(ds.y_train, y_pred_train),
                "active_code_fraction": active_fraction(A_train),
                "exact_zero_fraction": exact_zero_fraction(A_train),
            },
            "val": {
                "reconstruction_mse": reconstruction_mse(X_val, X_hat_val),
                "linear_probe": classification_metrics(ds.y_val, y_pred_val),
                "active_code_fraction": active_fraction(A_val),
                "exact_zero_fraction": exact_zero_fraction(A_val),
            },
            "test": {
                "reconstruction_mse": reconstruction_mse(X_test, X_hat_test),
                "linear_probe": classification_metrics(ds.y_test, y_pred_test),
                "active_code_fraction": active_fraction(A_test),
                "exact_zero_fraction": exact_zero_fraction(A_test),
            },
        },
    }

    save_json(metrics, output_dir / "digits_metrics.json")
    np.save(output_dir / "basis_phi.npy", model.phi_)
    return metrics
