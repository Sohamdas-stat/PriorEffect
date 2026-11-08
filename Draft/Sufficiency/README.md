# Sufficiency: Reimherr and Wiesenfarth

## Separate Gaussian and Poisson jobs

The two standalone programs below split the requested examples from the original
`Sufficiency_RHWF.cpp`. Neither includes the Bernoulli/Beta example. They write
only their named PDF under `output_dir`; no CSV, sampling bank, or other result
file is written. The original combined source is retained below for reference.

### Job 2: Gaussian Reimherr comparison

`Reimherr_comparison.cpp` produces `Reimherr_comparison.pdf`, with two square
panels side by side. The left panel uses an informative normal target and a
flat baseline. The right panel swaps these priors. In both panels, Y is drawn
with replacement from the same observed dataset, and theta-star is the posterior
mean under that panel's baseline given X. Thus the right panel recomputes its
reference using the informative prior. It does not just negate the left curve.
The x-axis is the informative prior's mean in both panels.

The default engine retains the original actual-bootstrap calculation, including
its seeds, shared draws across the grid, and lower-median-integer tie rule.
`--engine exact` integrates empirical resampling moments and ignores inner
replication counts. `conditional` and `mc` both use sampled bootstrap datasets
for this resampling-only job. Negative values are reported as calculated, with
no clamping or forced sign. A finite ESS search can reach its boundary.

```bash
c++ -O3 -std=c++17 -pthread Reimherr_comparison.cpp -o Reimherr_comparison
./Reimherr_comparison \
  --N 20 --grid 201 --ess-max 19 \
  --mu-min -4 --mu-max 4 --prior-variance 0.2 \
  --true-mean 0 --data-sd 1 --model-variance 1 \
  --baseline jeffreys --engine conditional \
  --obs-reps 1 --ess-reps 1000 --samp-reps 1000 \
  --data-seed 20261015 --sampling-seed 20261031 \
  --n-jobs 4 --progress-messages 10 --output-dir "$PWD/output_dir"
```

### Job 1: Poisson RH/WF variations

`RHWF_variations.cpp` produces `RHWF_variations.pdf`, with these four curves:

1. Reimherr: target prior predictive; theta-star = target prior mean.
2. Reimherr: observed baseline posterior predictive; theta-star = theta-hat-b.
3. Reimherr: empirical resampling; theta-star = theta-hat-b.
4. Wiesenfarth: independent Y_i ~ Poisson(theta-hat-b); theta-star = theta-hat-b.

The three Reimherr calculations preserve the original engines, RNG streams,
losses, and averaging order. Wiesenfarth uses the fixed plug-in rate, without
mixing over a latent posterior parameter. Under `conditional` and `exact`, its
loss is evaluated analytically using E(S_k) = Var(S_k) = k * theta-hat-b.
Under `mc`, actual iid Poisson datasets are sampled and their losses averaged
before minimization. `--predictive-mode` affects only the RH predictive schemes.
Wiesenfarth's loss remains squared posterior-mean error, without posterior
variance, and its matching remains U_pi(N-m) versus U_b(N).

```bash
c++ -O3 -std=c++17 -pthread RHWF_variations.cpp -o RHWF_variations
./RHWF_variations \
  --N 20 --grid 201 --ess-max 19 \
  --alpha-min 1 --alpha-max 40 --prior-rate 5 --true-rate 4 \
  --baseline jeffreys --engine conditional --predictive-mode shared \
  --obs-reps 1 --ess-reps 1000 --samp-reps 1000 \
  --data-seed 20261015 --sampling-seed 20261031 \
  --n-jobs 4 --progress-messages 10 --output-dir "$PWD/output_dir"
```

Both programs support `--help`. In a Great Lakes allocation, prefix the run
commands with `srun` and use `--n-jobs "$SLURM_CPUS_PER_TASK"`. Gamma parameters
are shape/rate. Within each model, observations are generated once per observed
replicate and reused across prior settings and methods. All computations stay
in memory until the PDF is rendered.

## Original combined program

`Sufficiency_RHWF.cpp` is a standalone C++17 program with no external dependencies.
It saves one vector PDF, `output_dir/Sufficiency_RHWF.pdf`, with three panels and
six legend entries. Blue denotes Reimherr, orange denotes Wiesenfarth; solid,
dashed, and dotted lines denote the three sampling schemes.

## Build and run

```sh
cd /Users/sohamdas/Desktop/PriorEffect/Python/Draft/Sufficiency
c++ -O3 -std=c++17 -pthread Sufficiency_RHWF.cpp -o Sufficiency_RHWF
./Sufficiency_RHWF
./Sufficiency_RHWF --help
```

Defaults: `N=20`, `obs-reps=1`, `ess-reps=1000`, `samp-reps=1000`, `grid=201`.
One dataset per model is generated once and reused across the entire grid,
methods, schemes, and ESS replicates. Increasing `obs-reps` generates that many
independent datasets for each model. The PDF shows the mean estimated ESS.

For a denser grid and more observed datasets:

```sh
./Sufficiency_RHWF --grid 401 --obs-reps 10 --ess-reps 1000 --samp-reps 1000 --n-jobs 6
```

To change the three horizontal ranges and the output filename:

```sh
./Sufficiency_RHWF --gaussian-mu-min -3 --gaussian-mu-max 3 \
  --poisson-alpha-min 1 --poisson-alpha-max 40 \
  --bernoulli-a-min 0.5 --bernoulli-a-max 12 \
  --pdf-name Sufficiency_custom.pdf
```

`--output-dir PATH` changes the destination. The default destination is beside the
source file, independent of the working directory used to run the binary.

## Models and baselines

| Model | Observations | Target | Default Jeffreys baseline | `epsilon` baseline |
|---|---|---|---|---|
| Gaussian mean | N(0,1), known model variance 1 | N(mu0,0.2) | flat | N(0,100) |
| Poisson | Poisson(4) | Gamma(alpha0,5), shape/rate | density proportional to lambda^(-1/2) | Gamma(0.5,0.1), shape/rate |
| Bernoulli | Bernoulli(0.3) | Beta(a0,5) | Beta(0.5,0.5) | Beta(1,1.1) |

```sh
./Sufficiency_RHWF --baseline epsilon
./Sufficiency_RHWF --gaussian-baseline epsilon --poisson-baseline jeffreys --bernoulli-baseline epsilon
```

Jeffreys posteriors are proper at every candidate sample size, including zero
Poisson counts or zero Bernoulli successes. Consequently, no automatic baseline
substitution is necessary. The proper alternatives are explicit options, not
changes made silently during a simulation. Their parameters and the generating
parameters are also configurable; see `--help`.

## Sampling and loss references

| Scheme | Sampling distribution | Loss reference theta_star |
|---|---|---|
| Target prior predictive | Draw a parameter from the target prior | Target prior mean: mu0, alpha0/prior_rate, or a0/(a0+b0) |
| Baseline posterior predictive | Draw a parameter from the observed baseline posterior | Observed baseline posterior mean |
| Resampling | Draw observations with replacement from the fixed observed dataset | Observed baseline posterior mean |

For predictive schemes, **one latent parameter is drawn per ESS replicate and
shared by all `samp-reps` Y datasets and all candidate sample sizes in that replicate**.
The next ESS replicate draws a fresh latent parameter. That sampled parameter and the fixed loss reference
theta_star have different roles; the reference remains as specified in the table.

For each ESS replicate, average the losses over `samp-reps` sampling replicates,
then minimize the absolute loss difference. Average the resulting minimizers over
`ess-reps`, then over `obs-reps`. The minimization is performed before averaging
ESS, not on the final average loss across all ESS replicates.

The two methods use:

- Reimherr: posterior variance plus squared posterior-mean error about theta_star;
  compare target U_pi(N) with baseline U_b(N+m).
- Wiesenfarth: squared posterior-mean error only;
  compare target U_pi(N-m) with baseline U_b(N).

The integer search is `-(N-1) <= m <= N-1` by default. `--ess-max M` restricts
it to `-M <= m <= M`, with `M<N`. Exact ties select the lower median minimizing
integer. A boundary value means a minimum within this finite search, not proof
of a matching root outside or inside the search range. Increasing the grid adds
hyperparameter resolution; genuine changes in the minimizer can remain abrupt.

## Closed-form acceleration

The default `--engine conditional --predictive-mode shared` draws one latent
parameter for each ESS replicate, then integrates the Y moments conditional on
that fixed draw. Thus it computes the conditional expectation that the average
of `samp-reps` simulated losses would estimate. There is no between-latent variance
inside this loss average. Variation from the latent parameter is retained across
ESS replicates, after each replicate's minimization.

For S_k=sum(Y), conditional on this draw:
E(S_k | latent)=k*latent and
Var(S_k | latent)=k*Var(Y | latent).
The posterior mean is affine in S_k for all three models; posterior variance is
constant, linear, or quadratic in S_k. These two moments suffice.

Under `--engine mc --predictive-mode shared`, the same latent is held fixed while
explicitly generating all `samp-reps` Y datasets. The averaged loss is minimized
once per ESS replicate. In the default conditional engine, `samp-reps` therefore
affects bootstrap resampling, but not the analytically integrated predictive loss.
Bootstrap resampling continues to generate fresh datasets from the fixed empirical
sample and does not use a latent parameter.

Baseline-posterior and bootstrap sufficient-statistic moments are cached and reused
across the target grid and both methods. Target-prior sampling does not depend on
observed X and is paired across observed replicates. Gaussian latent draws are
reused through a location/scale transformation. Fixed seeds produce the same
curves regardless of worker count.

Two additional engines are available:

```sh
# Integrate both latent parameters and Y exactly; no ESS/sampling Monte Carlo.
./Sufficiency_RHWF --engine exact --pdf-name Sufficiency_exact.pdf

# Explicitly generate complete Y paths; use smaller counts for an exploratory run.
./Sufficiency_RHWF --engine mc --grid 31 --ess-reps 20 --samp-reps 200 \
  --pdf-name Sufficiency_full_mc.pdf
```

`--engine exact` ignores `--ess-reps`, `--samp-reps`, and `--sampling-seed`, since
there is no inner simulation. This optional exact engine integrates the latent parameter **before** minimizing,
so it estimates a different quantity from the default shared-latent-per-ESS
procedure, which averages minimizers **after** drawing the latent. The two results
need not agree even with arbitrarily many ESS replicates.

`--predictive-mode iid` is an optional alternative that draws each Y independently
from its marginal predictive distribution. The default is `shared`, as requested.
Under `iid`, the sum variance instead has k times the total single-observation
predictive variance. Resampling is always iid from the empirical distribution.

Only the PDF is saved; no raw-result arrays or CSV files are exported. The terminal
reports configuration, percentage progress, elapsed time, estimated time left,
worker count, and the output path.

## Figure reference lines

The figure has no titles, subtitles, or footer. Its six legend entries are arranged
in two columns, with Reimherr on the left and Wiesenfarth on the right.
Thin black dashed lines mark nominal ESS; bold black dotted lines mark the no-conflict position:

| Panel | Nominal ESS | Prior mean equals truth at |
|---|---|---|
| Gaussian | model variance / target prior variance (default 5) | mu0 = true mean (default 0) |
| Poisson | target prior rate (default 5) | alpha0 = prior rate * true rate (default 20) |
| Beta–Bernoulli | a0 + b0 - 2, as requested (default a0 + 3) | a0 = b0*p/(1-p) (default 15/7) |

These lines track shell-configured parameters and are clipped to the plotted range.

## ESS sign and axis ticks

Wiesenfarth varies the target sample size k=N-m and reports ESS m=N-k.
For N=20, k=15 reports +5; k=25 reports -5. The change in target
sample size, k-N, has the opposite sign and is not the reported ESS.
Reimherr varies the baseline size k=N+m and reports m=k-N.

Poisson x ticks are 1, 10, 20, 30, 40. Beta–Bernoulli ticks are
0.5, 1, b0*p/(1-p), 5, 7, 8, where p is the true generating probability.
The default true_a0 is 15/7; its tick label is rounded to 2, while its exact coordinate is retained. Ticks outside a custom
plotting range are omitted; duplicate tick values are removed.

Both methods use the same scheme-to-curve mapping. Their different loss functions
and matching directions do not guarantee the same ordering of scheme peak heights.

The default Poisson target-shape range is `[1,40]` (override with
`--poisson-alpha-min` / `--poisson-alpha-max`). The legend's theta_hat_q_b
is always the observed baseline posterior mean E_b[theta | X_N]. In default
shared mode, each predictive scheme draws one latent parameter per ESS replicate,
reused across all sampling replicates and candidate sample sizes. This latent
parameter is distinct from the fixed posterior-mean loss reference.

The default shape ranges are Poisson alpha0 in [1,40] and Bernoulli a0 in [0.5,8].
Each nominal-ESS reference is labeled at its upper right; the Beta label is rotated
parallel to the sloped a0+b0-2 reference line.

Nominal ESS labels use regular Helvetica. Tick values outside the configured x-axis ranges are omitted.

## Exact grid anchors and target-prior predictive review

`--grid` must be at least 3. Each grid includes its exact lower and upper bounds.
When the no-conflict point lies strictly inside the interval, the nearest interior
point is replaced by that exact value; the grid count is unchanged. This applies
to both simulation and plotting. Beta defaults are [0.5,8], with the exact anchor
15/7; only its displayed tick label is rounded to an integer.

For the target-prior scheme in default conditional/shared mode, one latent draw
is made per ESS replicate and the fixed loss reference is the target prior mean.
Wiesenfarth evaluates squared posterior-mean error only, comparing the target at
N-m observations with the baseline at N, minimizes for that ESS replicate, then
averages the minimizers. The target prior is not updated with observed X to
generate these draws. This scheme is independent of X, so its sampled moments
are reused across observed replicates.

For Beta(a,b), reference r=a/(a+b) equal to the target prior mean, and
latent p fixed within the ESS replicate, the exact target loss at size k is
`[k*p*(1-p) + (a+k*p-r*(a+b+k))^2] / (a+b+k)^2`.
This is implemented by `expected_losses()` with between-latent variance zero;
no posterior variance is added for Wiesenfarth. The reference changes with the prior hyperparameter. For Gaussian target-prior
sampling with fixed prior variance and a flat baseline, translation invariance
therefore makes the curve flat across mu0.

The legend has two columns and three rows. Each method lists target prior
predictive with theta_star=theta_pi, and baseline posterior predictive and
resampling with theta_star=theta_hat_b (the observed baseline posterior mean).
Here theta_star labels the loss reference; the sampled generating latent remains
one separate draw from the selected predictive mixing distribution per ESS replicate.
Target-posterior predictive sampling has been removed.

## Poisson reference alignment

The Poisson reference line is at alpha0=prior_rate*true_rate=20 by default.
Both simulation and plotting use the same anchored x grid and coordinate mapping.
The geometric midpoint of [1,40] is 20.5, not 20. Observed-data reference means,
prior shrinkage, and the discrete minimization can place curve peaks away from 20;
the reference line is not moved to force alignment with an estimated peak.

Plot text sizes: ticks and nominal ESS labels 16 pt, axis labels 22 pt, and legend
entries 17 pt. The two-column legend has increased row spacing. Target-prior
reference notation is theta_star=theta_pi, with no hat on theta_pi.
