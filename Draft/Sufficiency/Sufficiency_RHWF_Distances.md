# Reimherr and Wiesenfarth designs with original loss, KL and W2

`Sufficiency_RHWF_Distances.cpp` is a separate derivative. It leaves `Sufficiency_RHWF.cpp` unchanged and produces six curves in each of three panels, with two method colors and three loss line styles.

| Design | Y sampling | Target posterior P | Baseline posterior Q |
|---|---|---|---|
| Reimherr | Resample fixed observed X with replacement | q_pi(Y^N) | q_b(Y^(N+m)) |
| Wiesenfarth | Observed baseline posterior predictive | q_pi(Y^(N-m)) | q_b(Y^N) |

For each design, three criteria are minimized over integer m in [-ess_max, ess_max]:

1. Original loss: `abs(average L(P) - average L(Q))`. Reimherr uses posterior variance plus squared posterior-mean error; Wiesenfarth uses squared posterior-mean error only. Both use the **observed baseline posterior mean** as the error reference.
2. KL: `KL(P || Q)`, always target to baseline.
3. W2: `W2(P,Q)`. KL and W2 each use one Y dataset per ESS replicate; `samp_reps` does not apply to them.

These KL and W2 curves are distance-based variants of the two sampling/augmentation designs. They are not the original moment-loss criteria.

Generate a nested path of N+ess_max observations per sampling replicate. Each candidate posterior uses its corresponding prefix, so the two posteriors share min(target_size,baseline_size) observations. KL and W2 share the first MSE path within a design and use no subsequent sampling replicates. Wiesenfarth draws **one** parameter from q_b(theta | observed X_N) per ESS replicate and retains it across every samp_rep and candidate m. Reimherr uses bootstrap observations directly, with no latent draw.

Average only the original MSE losses over samp_reps before minimizing. For KL and W2, minimize the distance calculated from one nested Y path per ESS replicate. Then average all resulting ESS estimates over ess_reps and obs_reps. Since each ESS replicate has its own seed, changing samp_reps does not change KL/W2 curves with all other settings fixed. Exact ties use the lower median minimizer. Positive m means baseline augmentation for Reimherr and target reduction for Wiesenfarth: target size 15 at N=20 gives Wiesenfarth ESS +5. Observed datasets stay fixed across the grid and losses.

Posterior moments and KL are analytic for all three examples. Normal W2 is analytic; Gamma and Beta W2 use Gauss-Legendre integration of squared quantile differences followed by a square root. The numerical integration has 64 nodes by default, configurable with `--w2-nodes 32|64|128`. Posterior features, Gamma quantiles, and discrete sufficient-statistic pairs are cached. Distance caches are cleared between the two designs to preserve their different sample-size interpretations. No MCMC is used.

MSE expectations over Y use Monte Carlo averages within an ESS replicate. KL/W2 use one simulated dataset per ESS replicate and average only the resulting ESS estimates across replicates. This derivative does not accept the original file's `--engine` or `--predictive-mode` flags. The original-loss curves have the same loss definitions, but finite-simulation results can differ from the conditional-integration engine in `Sufficiency_RHWF.cpp`.

Defaults retain N=20, ess_max=19, obs_reps=1, ess_reps=1000, samp_reps=1000, grid=201. The model settings remain:

- Gaussian observations N(0,1), target N(mu0,0.2), flat Jeffreys baseline, mu0 in [-4,4].
- Poisson(4) observations, target Gamma(alpha0,5) in shape/rate form, Jeffreys baseline proportional to lambda^(-1/2), alpha0 in [1,40].
- Bernoulli(0.3) observations, target Beta(a0,5), Jeffreys Beta(0.5,0.5), a0 in [0.5,8].

`--baseline epsilon` selects N(0,100), Gamma(0.5,0.1), and Beta(1,1.1); individual baseline parameters and model settings remain configurable. `--help` lists all options.

The PDF retains the black dashed nominal ESS references (5, 5, and a0+b0-2 by default), bold dotted no-conflict lines (0, 20, and 15/7), exact grid endpoints and no-conflict anchors. The Beta no-conflict tick label is rounded to 2, with its coordinate at 15/7. Nominal ESS is a reference, not a constraint on the estimated minimizers. There are no titles or footnotes. Tick and nominal-label text is 16 pt, axis labels 22 pt, and legend text 17 pt. The legend has two columns and three rows: solid MSE (the original loss for each method), dashed KL, dotted W2. Legend entries use the format `Reimherr / resampling + MSE` and `Wiesenfarth / baseline posterior predictive + MSE`, with corresponding KL and W2 entries. The MSE label does not change either original loss formula.

Build and run:

```sh
cd /Users/sohamdas/Desktop/PriorEffect/Python/Draft/Sufficiency

c++ -O3 -std=c++17 -pthread \
  -isystem /Users/sohamdas/anaconda3/include \
  Sufficiency_RHWF_Distances.cpp -o Sufficiency_RHWF_Distances

./Sufficiency_RHWF_Distances \
  --N 20 --ess-max 19 \
  --obs-reps 100 --ess-reps 100 --samp-reps 1000 \
  --grid 201 --baseline jeffreys \
  --gaussian-mu-min -4 --gaussian-mu-max 4 \
  --poisson-alpha-min 1 --poisson-alpha-max 40 \
  --bernoulli-a-min 0.5 --bernoulli-a-max 8 \
  --w2-nodes 64 --n-jobs 7 --progress-messages 10 \
  --data-seed 20261015 --sampling-seed 20261031 \
  --output-dir /Users/sohamdas/Desktop/PriorEffect/Python/Draft/Sufficiency/output_dir \
  --pdf-name Sufficiency_RHWF_Distances.pdf
```

Use `--obs-reps 1` for one fixed observed dataset per model. The only simulation output saved is the PDF. Source was inspected without compiling or running, as requested.
