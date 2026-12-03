# Experiment artifacts

Each run should have its own output directory. Do not overwrite prior results.

Recommended naming:

```
results/
  pilot-seed0-1-2/
    config.json
    metrics.csv
    summary.json
```

Record the Git commit, Python/PyTorch/scikit-learn versions, hardware, and exact command when publishing results. The CLI currently records experiment settings and metrics; environment metadata and immutable run IDs are planned follow-up work.
