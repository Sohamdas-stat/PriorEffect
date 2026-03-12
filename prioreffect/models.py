import numpy as np
from scipy import stats
from scipy.stats import norm
from distributions import NormalDist, KDEPosterior

# Bayesian model objects
class BayesianModel:
    """
    Interface:
        posterior(y, prior_dist) -> Distribution
        posterior_predictive(posterior_dist, size) -> ndarray
        prior_predictive(prior_dist, size) -> ndarray
    """
    def posterior(self, y, prior_dist):
        raise NotImplementedError

    def posterior_predictive(self, posterior_dist, size, rng=None):
        raise NotImplementedError

    def prior_predictive(self, prior_dist, size, rng=None):
        raise NotImplementedError


class NormalMeanKnownVarModel(BayesianModel):
    """
    X | mu ~ N(mu, sigma^2), sigma known
    prior on mu is assumed NormalDist
    """
    def __init__(self, sigma):
        self.sigma = float(sigma)

    def posterior(self, y, prior_dist):
        if not isinstance(prior_dist, NormalDist):
            raise ValueError("NormalMeanKnownVarModel requires NormalDist prior.")
        m, v = posterior_normal(y, self.sigma, prior_dist.mu, prior_dist.sd)
        return NormalDist(m, np.sqrt(v))

    def posterior_predictive(self, posterior_dist, size, rng=None):
        rng = np.random.default_rng() if rng is None else rng
        mu_post = posterior_dist.mean()
        v_post = posterior_dist.var()
        return rng.normal(loc=mu_post, scale=np.sqrt(self.sigma**2 + v_post), size=size)

    def prior_predictive(self, prior_dist, size, rng=None):
        rng = np.random.default_rng() if rng is None else rng
        mu_star = prior_dist.sample(size, rng=rng)
        return rng.normal(loc=mu_star, scale=self.sigma, size=size)

    def loglikelihood_theta(self, theta, y):
        y = np.asarray(y, dtype=float)
        return float(np.sum(norm.logpdf(y, loc=theta, scale=self.sigma)))

    def sample_given_theta(self, theta, m, rng=None):
        rng = np.random.default_rng() if rng is None else rng
        return rng.normal(loc=theta, scale=self.sigma, size=m)


class TLocationModelIS(BayesianModel):
    """
    X | mu ~ t_df(mu, scale), only location mu unknown
    prior on mu is NormalDist

    Posterior approximation:
        importance sampling + weighted resampling + KDEPosterior
    """
    def __init__(
        self,
        df=3,
        scale=1.0,
        n_proposal=20000,       # number of proposal draws
        n_resample=4000,        # posterior draws after weighted resampling
        proposal_loc="median",  # "mean" or "median"
        proposal_scale_factor=2.0,
        proposal_scale_min=0.5,
        eps=1e-300
    ):
        self.df = df
        self.scale = scale
        self.n_proposal = n_proposal
        self.n_resample = n_resample
        self.proposal_loc = proposal_loc
        self.proposal_scale_factor = proposal_scale_factor
        self.proposal_scale_min = proposal_scale_min
        self.eps = eps

    def _proposal_params(self, y, prior_dist):
        y = np.asarray(y, dtype=float)
        n = len(y)

        if n == 0:
            # posterior = prior
            return prior_dist.mu, prior_dist.sd

        if self.proposal_loc == "mean":
            loc = float(np.mean(y))
        else:
            loc = float(np.median(y))

        # empirical scale for location parameter
        if n > 1:
            emp_sd = float(np.std(y, ddof=1))
        else:
            emp_sd = self.scale * np.sqrt(self.df / max(self.df - 2, 1e-8)) if self.df > 2 else self.scale

        loc_sd = emp_sd / np.sqrt(max(n, 1))
        prop_sd = max(loc_sd, self.proposal_scale_min) * self.proposal_scale_factor

        return loc, prop_sd

    def _log_prior(self, mu, prior_dist):
        return norm.logpdf(mu, loc=prior_dist.mu, scale=prior_dist.sd)

    def _log_likelihood(self, mu, y):
        """
        mu can be vector of shape (S,)
        return vector loglik of shape (S,)
        """
        mu = np.asarray(mu, dtype=float)
        y = np.asarray(y, dtype=float)

        # broadcasting: y[:, None] - mu[None, :]
        loglik_mat = stats.t.logpdf(
            y[:, None],
            df=self.df,
            loc=mu[None, :],
            scale=self.scale
        )
        return np.sum(loglik_mat, axis=0)

    def posterior(self, y, prior_dist, random_seed=123, return_diagnostics=False):
        if not isinstance(prior_dist, NormalDist):
            raise ValueError("TLocationModelIS currently requires NormalDist prior.")

        y = np.asarray(y, dtype=float)
        rng = np.random.default_rng(random_seed)

        # special case: no data -> posterior = prior
        if len(y) == 0:
            post = NormalDist(prior_dist.mu, prior_dist.sd)
            if return_diagnostics:
                return post, {
                    "ess": np.nan,
                    "proposal_loc": prior_dist.mu,
                    "proposal_sd": prior_dist.sd
                }
            return post

        # proposal g(mu)
        g_loc, g_sd = self._proposal_params(y, prior_dist)
        mu_prop = rng.normal(loc=g_loc, scale=g_sd, size=self.n_proposal)

        # log target up to normalizing constant
        log_target = self._log_prior(mu_prop, prior_dist) + self._log_likelihood(mu_prop, y)

        # log proposal
        log_g = norm.logpdf(mu_prop, loc=g_loc, scale=g_sd)

        # log importance weights
        log_w = log_target - log_g

        # stabilize
        log_w_max = np.max(log_w)
        w_unnorm = np.exp(log_w - log_w_max)
        w_sum = np.sum(w_unnorm)

        if not np.isfinite(w_sum) or w_sum <= 0:
            raise RuntimeError("Importance weights collapsed. Try larger proposal_scale_factor or different proposal.")

        w = w_unnorm / w_sum

        # importance sampling ESS
        ess = 1.0 / np.sum(w**2)

        # weighted resampling -> approximate posterior draws
        idx = rng.choice(len(mu_prop), size=self.n_resample, replace=True, p=w)
        mu_post = mu_prop[idx]

        post = KDEPosterior(mu_post)

        if return_diagnostics:
            return post, {
                "ess": float(ess),
                "proposal_loc": float(g_loc),
                "proposal_sd": float(g_sd),
                "max_weight": float(np.max(w)),
                "min_weight": float(np.min(w))
            }

        return post

    def posterior_predictive(self, posterior_dist, size, rng=None):
        rng = np.random.default_rng() if rng is None else rng
        mu_star = posterior_dist.sample(size=size, rng=rng)
        return stats.t.rvs(df=self.df, loc=mu_star, scale=self.scale, size=size, random_state=rng)

    def prior_predictive(self, prior_dist, size, rng=None):
        rng = np.random.default_rng() if rng is None else rng
        mu_star = prior_dist.sample(size=size, rng=rng)
        return stats.t.rvs(df=self.df, loc=mu_star, scale=self.scale, size=size, random_state=rng)

    def loglikelihood_theta(self, theta, y):
        y = np.asarray(y, dtype=float)
        return float(np.sum(stats.t.logpdf(y, df=self.df, loc=theta, scale=self.scale)))

    def sample_given_theta(self, theta, m, rng=None):
        rng = np.random.default_rng() if rng is None else rng
        return stats.t.rvs(df=self.df, loc=theta, scale=self.scale, size=m, random_state=rng)
