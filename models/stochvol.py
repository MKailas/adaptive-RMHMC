""" stochvol.py

Stochastic (AR(1)) volatility model.
"""

import logging


import numpy as np
try:
    import jax.numpy as jnp
except ModuleNotFoundError:
    logging.warning("JAX not loaded.")


from .base import BaseModel


class Model(BaseModel):
    """
    Stochastic volatility model.

    Arguments
    ---------
    data : array
    phi_prior_alpha : float
    phi_prior_beta : float
        Parameters for beta prior.
    sigma2_prior_alpha : float
    sigma2_prior_beta : float
        Parameters for inverse gamma prior.
    kappa_prior_alpha : float
    kappa_prior_beta : float
        Parameters for lognormal prior.
    """
    def __init__(self,
                 data,
                 phi_prior_alpha=20,
                 phi_prior_beta=1.5,
                 sigma2_prior_alpha=10,
                 sigma2_prior_beta=0.05,
                 log_kappa_mean=0.,
                 log_kappa_std=1.):
        dimension = data.shape[0] + 3

        super().__init__(dimension)

        self.data = data

        self.phi_prior_alpha, self.phi_prior_beta = \
            phi_prior_alpha, phi_prior_beta

        self.sigma2_prior_alpha, self.sigma2_prior_beta = \
            sigma2_prior_alpha, sigma2_prior_beta

        self.log_kappa_mean, self.log_kappa_std = \
            log_kappa_mean, log_kappa_std

    def get_logpdf(self):
        T = self.data.shape[0]

        def logpdf(params):
            kappa_raw, phi_raw, sigma2_raw = params[0], params[1], params[2]
            x = params[-T:]

            kappa = jnp.exp(kappa_raw)
            prior_pdf = -(kappa_raw - self.log_kappa_mean)**2 \
                / (2 * self.log_kappa_std**2)

            phi = (jnp.exp(phi_raw) - 1) / (jnp.exp(phi_raw) + 1)
            #prior_pdf += (self.phi_prior_alpha-1) * jnp.log(phi) \
            #    + (self.phi_prior_beta-1) * jnp.log(1-phi)
            #prior_pdf += jnp.log(1 - phi**2)

            prior_pdf += -(phi_raw - self.phi_prior_alpha)**2 \
                / (2 * self.phi_prior_beta**2)

            sigma2 = jnp.exp(sigma2_raw)
            prior_pdf += -self.sigma2_prior_alpha * jnp.log(sigma2) \
                - self.sigma2_prior_beta / sigma2
            prior_pdf += sigma2_raw

            log_likelihood = -x[0]**2 * (1 - phi**2) / (2 * sigma2) \
                - jnp.log(sigma2) / 2

            log_likelihood += -jnp.sum((x[1:] - phi*x[:-1])**2) / (2*sigma2) \
                - (T-1) * jnp.log(sigma2) / 2

            log_likelihood += -jnp.sum(self.data**2
                                       / (2 * kappa**2 * jnp.exp(x))) \
                - T * jnp.log(kappa) - jnp.sum(x) / 2

            return prior_pdf + log_likelihood

        return logpdf
