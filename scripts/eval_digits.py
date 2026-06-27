#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path
import json

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=str, default="results")
    args = parser.parse_args()

    metrics_path = Path(args.output_dir) / "digits_metrics.json"
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
