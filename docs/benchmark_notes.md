# Benchmark Notes

## Why digits?

The attached DVBL paper is a theory-heavy paper defining a broad optimization framework. It does not provide an official benchmark suite or reference training code. To produce real, reproducible metrics in a local environment, the repo uses the standard `sklearn` digits benchmark.

This gives:
- a standard public dataset
- no network download requirement
- a compact feature dimension aligned with matrix-factorization style methods
- fast end-to-end training for validation and test reporting

## Metrics

We report:
- reconstruction mean squared error
- linear-probe classification accuracy on inferred sparse codes
- macro F1
- active-code fraction
- mean mutual coherence of learned basis atoms

These metrics are appropriate for an adaptive basis learning method because they test both:
1. representational fidelity
2. downstream usefulness of the learned coefficients
