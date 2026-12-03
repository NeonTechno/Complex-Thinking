# Cloud execution and publishing

## Start cheaply

The first benchmark is CPU-friendly. Use the GitHub-hosted Colab notebook at `notebooks/01_real_vs_complex_pilot.ipynb` for a quick run. Do not request a GPU until profiling shows CPU is a bottleneck.

## Modal

Modal is suitable for parallel seed sweeps and GPU experiments. Keep the experiment function deterministic, pin dependencies, and save artifacts to persistent storage. Modal Notebooks support interactive GPU-backed experimentation; Modal Functions can later fan out independent seeds.

## Hugging Face

Recommended progression:

1. Keep source code and experiment protocol in this GitHub repository.
2. Upload the notebook to a Hugging Face Space or a dedicated research repository so it can be opened in Colab.
3. Publish model checkpoints only after a run is reproducible.
4. Publish raw metrics and configuration as a Hugging Face Dataset repository.
5. If a trained model is worth sharing, create a Model repository with a model card describing architecture, intended use, limitations, and evaluation setup.

The Hugging Face Hub supports Git-versioned model, dataset, and Space repositories. Hugging Face Jobs can execute training scripts remotely; use a short smoke test before a larger run and keep tokens in managed secrets, never in source control.

## Future agentic CLI

The planned experiment agent should be a thin orchestration layer over this project's CLI, not an unrestricted shell agent. It should:
- propose an experiment configuration;
- validate it against an allowlisted schema;
- estimate compute and require approval above a budget;
- run only allowlisted commands in an isolated workspace;
- record Git commit, config, environment, logs, metrics, and artifact hashes;
- compare runs and produce a report;
- never silently modify the research protocol or overwrite previous results.

The agent must distinguish observed results from hypotheses and must not claim statistical significance without a suitable analysis.
