'''
train_digits.py: CLI wrapper that loads a YAML config, runs dvbl.training.run_digits_experiment, 
times the run, and prints/saves validation and test metrics (accuracy and reconstruction MSE) to 
the specified results directory.

Andrew Kiruluta, UC Berkeley, April 2026.
'''
#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path
import time
sys.path.append(str(Path(__file__).resolve().parents[1]))

from dvbl.training import run_digits_experiment
from dvbl.utils import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/digits.yaml")
    parser.add_argument("--output-dir", type=str, default="results")
    args = parser.parse_args()

    start = time.time()
    config = load_yaml(args.config)
    metrics = run_digits_experiment(config, args.output_dir)
    elapsed = time.time() - start

    print("DVBL digits benchmark complete.")
    print(f"Elapsed seconds: {elapsed:.3f}")
    print("Validation accuracy:", metrics["splits"]["val"]["linear_probe"]["accuracy"])
    print("Test accuracy:", metrics["splits"]["test"]["linear_probe"]["accuracy"])
    print("Test reconstruction MSE:", metrics["splits"]["test"]["reconstruction_mse"])
    print("Metrics written to:", Path(args.output_dir) / "digits_metrics.json")


if __name__ == "__main__":
    main()
