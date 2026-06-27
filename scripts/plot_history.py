#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path
import csv

import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history-csv", type=str, default="results/digits_history.csv")
    parser.add_argument("--out", type=str, default="results/digits_loss_curve.png")
    args = parser.parse_args()

    iters = []
    train_obj = []
    train_mse = []
    val_mse = []
    with open(args.history_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            iters.append(int(row["iteration"]))
            train_obj.append(float(row["train_objective"]))
            train_mse.append(float(row["train_recon_mse"]))
            val_mse.append(float(row["val_recon_mse"]) if row["val_recon_mse"] not in ("", "None") else None)

    plt.figure(figsize=(7, 4.5))
    plt.plot(iters, train_obj, label="train objective")
    plt.plot(iters, train_mse, label="train recon mse")
    if any(v is not None for v in val_mse):
        plt.plot(iters, val_mse, label="val recon mse")
    plt.xlabel("Iteration")
    plt.ylabel("Value")
    plt.title("DVBL Training History")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.out, dpi=150)
    print(f"Wrote plot to {args.out}")


if __name__ == "__main__":
    main()
