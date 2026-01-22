import numpy as np
import pandas as pd
import pymc as pm
import arviz as az
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import norm
from scipy import stats as sp_stats

## Theoretical posterior normal distribution

def posterior_normal(y, sigma, mu0, tau):
    n = len(y)
    ybar = np.mean(y)
    prec = n / (sigma**2) + 1 / (tau**2)
    v = 1 / prec
    m = v * (n * ybar / (sigma**2) + mu0 / (tau**2))
    return float(m), float(v)

## Theoretical CI computing
def ci_normal(m, v, z):
    # v: sigma^2, m: mu, z: (1 - alpha/2) quantile
    s = np.sqrt(v)
    return float(m - z * s), float(m + z * s)

## Theoretical Coverage probability computing
def cp_normal(mA, vA, ciB):
    # theoretical CP
    L, U = ciB
    sA = np.sqrt(vA)
    return float(norm.cdf((U - mA)/sA) - norm.cdf((L - mA)/sA))

## Theoretical objective function computing
def obj_func(mA, vA, mB, vB, alpha=0.05):
    z = norm.ppf(1 - alpha/2)
    ciA = ci_normal(mA, vA, z)
    ciB = ci_normal(mB, vB, z)

    CP1 = cp_normal(mA, vA, ciB)
    CP2 = cp_normal(mB, vB, ciA)

    r1 = max(CP1, CP2)
    r2 = min(CP1, CP2)
    obj = (r1 - r2)**2 + (r2 - (1 - alpha))**2
    return CP1, CP2, r1, r2, obj, ciA, ciB

## Theoretical posterior predictive distribution sampling
def sample_ppd_normal(mu_post, v_post, sigma, m, rng):
    if m == 0:
        return np.array([], dtype=float)
    return rng.normal(loc=mu_post, scale=np.sqrt(sigma**2 + v_post), size=m)