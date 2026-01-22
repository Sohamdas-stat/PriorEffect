## Gaussian Gaussian with known variance

- Data generating distribution: $X_i \sim N(0, 1)$

- Sampling function: $X_i \mid \mu \sim N(\mu, 1)$

- Informative(target) prior: $\pi_1(\mu) \sim N(\mu_0, \tau^2 = 0.1)$

- Non-informative(base) prior: $\pi_2(\mu) \sim N(0, \tau^2 = 10^{6})$

- $\mu_0$ set to be:

```
mu0_values = np.concatenate([
    np.linspace(-5, -1, 41)[:-1],
    np.linspace(-1, 1, 101)[:-1],
    np.linspace(1, 5, 41)
])
```

- Replication: $R = 100$
- Data size: $n = 20$
- New sampling size: $M = 30$
- $\alpha = 0.05$
