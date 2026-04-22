""" negative_binomial.py

Negative binomial in the spirit of Poisson random effects model from
Livingstone and Zanella (2022).
"""

import logging


import numpy as np
try:
    import jax.numpy as jnp
    from jax.scipy.special import gammaln
except ModuleNotFoundError:
    logging.warning("JAX not loaded.")


from .base import BaseModel


class Model(BaseModel):
    """
    Negative binomial model.

    Arguments
    ---------
    mean : float or array
    cov : float or array
    """
    def __init__(self, y, sigma_mu=10., sigma_eta=1., alpha=1., beta=1.):
        self.I, self.n = y.shape

        super().__init__(self.I+2)

        self.sigma_mu = sigma_mu
        self.sigma_eta = sigma_eta
        self.alpha, self.beta = alpha, beta
        self.y = y

    def get_logpdf(self):
        def logpdf(parameters):
            mu, log_theta = parameters[0], parameters[1]
            eta = parameters[2:]
            theta = jnp.exp(log_theta)

            # Normal prior
            mu_lpdf = -0.5*jnp.square(mu) / self.sigma_mu**2

            # Normal prior
            eta_lpdf = -0.5*jnp.sum(jnp.square(eta - mu)) / self.sigma_eta**2

            # Inverse gamma prior
            theta_lpdf = -self.beta / theta - (self.alpha+1) * log_theta \
                + log_theta

            # Likelihood
            y_lpdf = jnp.sum(gammaln(self.y + theta)) \
                - self.I * self.n * gammaln(theta) \
                + jnp.sum(self.y * eta[:, None]) \
                + self.I * self.n * theta * log_theta \
                - jnp.sum(
                    (self.y + theta)
                    * (eta[:, None] + jnp.log1p(theta*jnp.exp(-eta[:, None]))))

            return mu_lpdf + eta_lpdf + theta_lpdf + y_lpdf

        return logpdf
