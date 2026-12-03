# Pilot experiment protocol

## Question

On a controlled two-dimensional classification task, how do the selected real-valued and complex-valued MLPs compare when evaluated on a noisier held-out distribution?

## Hypotheses

- H0: the complex model does not improve the selected metrics over the real baseline under this protocol.
- H1: the complex model improves at least one pre-registered metric without unacceptable degradation in other metrics or compute cost.

This pilot is exploratory. A result on two-moons does not establish a general advantage for complex-valued networks.

## Independent variables

- Model family: real MLP or complex MLP.
- Training seed.
- Test noise level.

## Outcomes

Primary: test accuracy and negative log-likelihood.

Secondary: expected calibration error, trainable scalar parameter count, and wall-clock training time.

## Controls and limitations

- Both models use identical train/test examples and labels for a given seed.
- Both models use Adam and the same learning rate and epoch budget.
- The baseline hidden width is doubled to reflect the two real channels (real and imaginary) in the complex model's hidden representation.
- Parameter counts are reported, not assumed equal. The complex model's linear maps have a structured parameterization, so equal width does not imply equal capacity.
- Training time is hardware- and software-dependent; record the runtime environment before drawing conclusions.
- The higher-noise test distribution is a controlled stress test, not a complete measure of robustness or uncertainty.

## Required next experiments

1. Run at least 10 seeds and report confidence intervals.
2. Tune both model families with the same validation budget.
3. Add a parameter-matched comparison.
4. Add a phase ablation: preserve magnitudes while randomizing or suppressing phase information in a controlled way.
5. Add calibration plots and corruption-severity curves.
6. Test on a second dataset before making broad claims.

## Reporting

Publish raw per-seed results, configuration, commit hash, software versions, device, and exact command. Never publish only the best seed.
