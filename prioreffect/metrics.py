import numpy as np
from scipy.stats import norm
from distributions import NormalDist

# Distance metrics
class DistanceMetric:
    def compute(self, P, Q, rng=None):
        raise NotImplementedError

class KLDivergence(DistanceMetric):
    """
    Standard KL(P || Q)
    - closed form if both are NormalDist
    - otherwise Monte Carlo using samples from P
    """
    def __init__(self, B=2000):
        self.B = B

    def compute(self, P, Q, rng=None):
        rng = np.random.default_rng() if rng is None else rng

        if isinstance(P, NormalDist) and isinstance(Q, NormalDist):
            mu1, sd1 = P.mean(), np.sqrt(P.var())
            mu2, sd2 = Q.mean(), np.sqrt(Q.var())
            return float(np.log(sd2 / sd1) + (sd1**2 + (mu1 - mu2)**2) / (2 * sd2**2) - 0.5)

        x = P.sample(self.B, rng=rng)
        return float(np.mean(P.logpdf(x) - Q.logpdf(x)))


class TruncatedKLDivergence(DistanceMetric):
    """
    Truncated KL_alpha(P || Q)
    - closed-form/MC hybrid for NormalDist vs NormalDist
    - MC generic version otherwise
    """
    def __init__(self, alpha=0.05, B=2000, eps=1e-12):
        self.alpha = alpha
        self.B = B
        self.eps = eps

    def compute(self, P, Q, rng=None):
        rng = np.random.default_rng() if rng is None else rng
        alpha = self.alpha

        # special fast case: both normal
        if isinstance(P, NormalDist) and isinstance(Q, NormalDist):
            mu1, sd1 = P.mean(), np.sqrt(P.var())
            mu2, sd2 = Q.mean(), np.sqrt(Q.var())

            a = norm.ppf(alpha/2, loc=mu1, scale=sd1)
            b = norm.ppf(1 - alpha/2, loc=mu1, scale=sd1)

            za = (a - mu1) / sd1
            zb = (b - mu1) / sd1

            Phi = norm.cdf
            phi = norm.pdf

            Pab = Phi(zb) - Phi(za)

            # truncated first moment under P
            EX = mu1 + sd1 * (phi(za) - phi(zb)) / Pab

            # truncated second moment under P
            EX2 = (
                mu1**2
                + 2 * mu1 * sd1 * (phi(za) - phi(zb)) / Pab
                + sd1**2 * (1 + (za * phi(za) - zb * phi(zb)) / Pab)
            )

            # E[(X-mu2)^2 | truncated P]
            EXmu2 = EX2 - 2 * mu2 * EX + mu2**2

            # E[(X-mu1)^2 | truncated P]
            EXmu1 = EX2 - 2 * mu1 * EX + mu1**2

            # E_{P_t}[log p(X) - log q(X)]
            core = np.log(sd2 / sd1) + EXmu2 / (2 * sd2**2) - EXmu1 / (2 * sd1**2)

            Qab = norm.cdf((b - mu2) / sd2) - norm.cdf((a - mu2) / sd2)

            return core + np.log(Qab / Pab)

        # generic MC case
        x = P.sample(self.B, rng=rng)

        if alpha > 0:
            a, b = np.quantile(x, [alpha/2, 1-alpha/2])
            xI = x[(x >= a) & (x <= b)]
            if len(xI) == 0:
                return np.nan
        else:
            a, b = None, None
            xI = x

        log_ratio = P.logpdf(xI) - Q.logpdf(xI)

        if alpha <= 0:
            return float(np.mean(log_ratio))
        else:
            QI = Q.prob_interval(a, b)
            QI = max(QI, self.eps)
            return float((1/(1-alpha)) * np.mean(log_ratio) + np.log(QI/(1-alpha)))


class MeanDifference(DistanceMetric):
    def compute(self, P, Q, rng=None):
        return float(abs(P.mean() - Q.mean()))


class VarianceDifference(DistanceMetric):
    def compute(self, P, Q, rng=None):
        return float(abs(P.var() - Q.var()))


class ObjectiveFunctionMetric(DistanceMetric):
    """
    Reuse your cp/objective function for approximately normal posteriors.
    If posterior is not NormalDist, approximate by sample mean/var.
    """
    def __init__(self, alpha=0.05):
        self.alpha = alpha

    def compute(self, P, Q, rng=None):
        mA, vA = P.mean(), P.var()
        mB, vB = Q.mean(), Q.var()
        CP1, CP2, r1, r2, obj, ciA, ciB = obj_func(mA, vA, mB, vB, alpha=self.alpha)
        return float(obj)