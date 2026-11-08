# Bernoulli five-method comparison

`Bernoulli_methods_compare.cpp` is self-contained C++17. It does not include or
modify `Bernoulli_CP_compare.cpp`. Its PDF renderer, typography, axis styling,
black dashed references, and below-plot legend are adapted from that file.
One panel contains Clarke, Morita, Reimherr, Lin, and Jones curves.

## Build and run

```bash
c++ -std=c++17 -O3 -pthread Bernoulli_methods_compare.cpp -o Bernoulli_methods_compare
./Bernoulli_methods_compare --grid 51 --obs-reps 10 --ess-reps 10 --samp-reps 10000 --L 100 --burn-in 100 --output-dir output_dir
```

The defaults match the supplied Bernoulli CP example: N=20, true_p=0.3,
a0 from 1 to 8, line_b0=7, and baseline Beta(1,1). The baseline is configurable
with `--base-a` and `--base-b`; it is not silently changed to Jeffreys.
`--line-grid` aliases `--grid`. There are no heatmaps in this program.

Workers use `SLURM_CPUS_PER_TASK` when available, otherwise cores minus one;
`--n-jobs` overrides that choice. `--progress-messages` controls the number of
progress updates, which report elapsed time and estimated remaining time.
Observation seed 20261015 and simulation seed 20261031 are separately configurable.
All five methods use the same observed datasets. Pseudo-data streams are paired
across prior-grid points and results do not depend on thread scheduling.

## Implemented definitions

- **Clarke:** minimize KL(target prior || baseline posterior), first over all
  observed-data multisets of size m, then over m=0,...,ess_max. With Bernoulli
  data the posterior depends only on the success count: all s=0,...,m are
  attainable if both observed outcomes occur, only s=0 for an all-zero sample,
  and only s=m for an all-one sample. This exhausts the distinct posterior
  candidates without enumerating duplicate index multisets. The proper baseline
  makes m=0 admissible. The result is deterministic conditional on observed data
  and is repeated across the requested ESS-replicate dimension.
- **Morita:** evaluate negative log-density second derivatives at the target
  prior mean. Simulate Bernoulli data at that same mean, average baseline
  posterior curvature over samp_reps datasets, and minimize |D0-Dm|. The supplied
  baseline is used; no separate diffuse Morita baseline is substituted. Because
  curvature is affine in the success count, Binomial(samp_reps,p) draws simulate
  the total successes at each position across those datasets. Prefix totals
  reproduce the joint Monte Carlo distribution exactly; they do not replace
  simulation with theoretical expectations.
- **Reimherr:** resample observed values, average posterior variance plus squared
  posterior-mean error relative to the observed baseline posterior mean, then
  minimize |U_target(N)-U_baseline(N+m)|. Nested prefixes reuse the same resampled
  datasets across candidate sizes. Long-double sample moments give exactly the
  average of these simulated quadratic losses, without storing every posterior.
- **Lin:** generate a nested Bernoulli path at the observed baseline posterior
  mean (a fixed plug-in probability, not a posterior draw). Minimize
  KL(q_baseline(.|X_N) || q_target(.|Y^(N-m))).
- **Jones:** generate a positive nested path using one target-observed-posterior
  probability draw, and an independent negative nested path using one
  baseline-observed-posterior probability draw. At each size, compare observed
  target versus augmented baseline and observed baseline versus augmented target.
  Select the lower branch minimum and negate the negative branch's sample size.
  An exact branch-minimum tie chooses positive, per the supplied sign rule.
  Wasserstein distances use actual logit random-walk Metropolis-Hastings chains
  with Jacobians, default L=100 retained states after 100 burn-in iterations.
  No quadrature or independent-draw substitute is used. Finite MCMC estimates
  have sampling error; acceptance percentages alone do not prove convergence.

Within each minimization, exact ties use the middle rank or the arithmetic mean
of the two middle ranks. Defaults use ess_max=N-1. The raw array is indexed by
prior grid, observed replicate, ESS replicate, and method. Plotting averages all
finite ESS estimates; no-overlap cases are not discarded (these are not CP losses).

## Outputs and reload

Under output_dir, the new prefix is `Bernoulli_methods_compare`:

- `.pdf`: vector line plot, no automatic viewer launch.
- `_raw.csv`: configuration metadata and all replicate ESS/loss values.
- `_summary.csv`: 51-point means and valid/NA counts per method.
- `_observations.csv`: every observed Bernoulli value used in the simulation.

```bash
./Bernoulli_methods_compare --mode plot --results output_dir/Bernoulli_methods_compare_raw.csv --output-dir replotted
```

Plot mode loads the saved simulation configuration, checks complete/nonduplicated
indices, and recreates the PDF without simulation. It does not overwrite raw data.
Plot curves are 3.0-width, with a shared five-method legend below. The black dashed
nominal ESS reference is slanted, as in the supplied Beta example, because it is
a0+b0-base_a-base_b; the vertical reference marks prior mean = true_p.

## Verification

```bash
c++ -std=c++17 -O2 -pthread tests/bernoulli_methods_regression.cpp -o /tmp/bernoulli_methods_regression
/tmp/bernoulli_methods_regression
```

Tests cover KL direction, exhaustive observed support for Clarke, m=0, tie ranks,
finite-sample quadratic losses, sampling laws, actual MCMC behavior and Beta
moments, and pooled NA omission. Smoke checks additionally verify full-grid runs,
thread determinism, saved-result round trips, and malformed-file rejection.
