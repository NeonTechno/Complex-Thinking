# Colab pilot — 2026-12-04

Source: [Google Colab notebook](https://colab.research.google.com/drive/11UA6KXDGN_AcE_odNOUkXmkXdYSH6zGE)

Run ID: `run-20261204T221707Z-d8e6b6`

This is a three-seed, 50-epoch exploratory comparison of the real and complex MLPs on noisy two-moons. It is published as a separate run; no previous result files were overwritten.

## Headline

- Real accuracy: 83.83% (sample SD 0.73 pp)
- Complex accuracy: 84.11% (sample SD 0.42 pp)
- Complex accuracy difference: +0.28 percentage points.
- Real mean NLL/ECE: 0.3614 / 0.0236
- Complex mean NLL/ECE: 0.3806 / 0.0528
- Parameters: real 4482; complex 2434.

## Interpretation and limitations

The accuracy difference is small and descriptive only. With three seeds, no inferential claim is justified. The models are not parameter-matched (4,482 vs 2,434 parameters), and the real model has better mean NLL and ECE. Training time is hardware/runtime dependent. Treat this as a smoke/pilot run, not evidence that complex networks generally outperform real networks.

See `metrics.csv`, `config.json`, and `summary.json` for the recorded values and configuration.
