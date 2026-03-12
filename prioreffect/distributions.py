import numpy as np
from scipy import stats
from scipy.stats import norm, gaussian_kde

# 1. Distribution objects: prior / posterior unified API
class Distribution:
    """
    Unified interface for prior/posterior/distribution approximation.
    """
    def sample(self, size, rng=None):
        raise NotImplementedError

    def logpdf(self, x):
        raise NotImplementedError

    def mean(self):
        raise NotImplementedError

    def var(self):
        raise NotImplementedError

    def interval(self, alpha=0.05, n = 5000):
        x = self.sample(n, rng=np.random.default_rng(123))
        return tuple(np.quantile(x, [alpha/2, 1-alpha/2]))

    def prob_interval(self, a, b, n = 5000):
        x = self.sample(5000, rng=np.random.default_rng(456))
        return float(np.mean((x >= a) & (x <= b)))


class NormalDist(Distribution):
    def __init__(self, mu, sd):
        self.mu = float(mu)
        self.sd = float(sd)

    def sample(self, size, rng=None):
        rng = np.random.default_rng() if rng is None else rng
        return rng.normal(loc=self.mu, scale=self.sd, size=size)

    def logpdf(self, x):
        return norm.logpdf(x, loc=self.mu, scale=self.sd)

    def mean(self):
        return self.mu

    def var(self):
        return self.sd**2

    def interval(self, alpha=0.05):
        z = norm.ppf(1 - alpha/2)
        return float(self.mu - z * self.sd), float(self.mu + z * self.sd)

    def prob_interval(self, a, b):
        return float(norm.cdf((b - self.mu)/self.sd) - norm.cdf((a - self.mu)/self.sd))


class EmpiricalDist(Distribution):
    """
    Simple empirical distribution based on samples.
    """
    def __init__(self, samples):
        self.samples = np.asarray(samples, dtype=float).ravel()

    def sample(self, size, rng=None):
        rng = np.random.default_rng() if rng is None else rng
        idx = rng.integers(0, len(self.samples), size=size)
        return self.samples[idx]

    def logpdf(self, x):
        # empirical distribution has no smooth density; use KDE fallback
        kde = gaussian_kde(self.samples)
        return _safe_log(kde(x))

    def mean(self):
        return float(np.mean(self.samples))

    def var(self):
        return float(np.var(self.samples, ddof=1))


class KDEPosterior(Distribution):
    """
    Posterior represented by samples + KDE.
    """
    def __init__(self, samples, bw_method=None):
        self.samples = np.asarray(samples, dtype=float).ravel()
        self.kde = gaussian_kde(self.samples, bw_method=bw_method)

    def sample(self, size, rng=None):
        rng = np.random.default_rng() if rng is None else rng
        idx = rng.integers(0, len(self.samples), size=size)
        return self.samples[idx]

    def logpdf(self, x):
        return _safe_log(self.kde(x))

    def mean(self):
        return float(np.mean(self.samples))

    def var(self):
        return float(np.var(self.samples, ddof=1))

    def interval(self, alpha=0.05):
        return tuple(np.quantile(self.samples, [alpha/2, 1-alpha/2]))

    def prob_interval(self, a, b):
        return float(self.kde.integrate_box_1d(a, b))