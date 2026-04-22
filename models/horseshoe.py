""" horseshoe.py

Linear models with horseshoe prior.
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
    Linear model.

    Arguments
    ---------
    data : array
    labels : array
    likelihood : string
        'logistic' or 'gaussian'
    noncentered : bool
    var : float or array
    tau : float
    """
    def __init__(self,
                 data,
                 labels,
                 likelihood='logistic',
                 noncentered=True,
                 var=None,
                 sigma_0=1.,
                 tau=1.):
        dimension = 2*data.shape[1] + 1

        super().__init__(dimension)

        self.data, self.labels = data, labels

        self.sigma_0, self.tau = sigma_0, tau

        if var is not None:
            self.var = np.asarray(var)
        else:
            self.var = np.asarray(1.)

        self.likelihood = likelihood
        self.noncentered = noncentered

    def _gaussian_likelihood(self, Xb):
        return -0.5*jnp.sum(jnp.square(Xb - self.labels) / self.var)

    def _logistic_likelihood(self, Xb):
        return -jnp.sum(jnp.log1p(jnp.exp(-self.labels*Xb)))

    def get_logpdf(self):
        N, p = self.data.shape

        X = np.concatenate([np.ones((N, 1)), self.data], axis=1)

        def logpdf(lam_beta):
            log_lam, beta_raw, beta_0 = \
                lam_beta[:p], lam_beta[p:-1], lam_beta[-1]
            lam = jnp.exp(log_lam)

            if self.noncentered:
                prior_pdf = \
                    -0.5*jnp.sum(jnp.square(beta_raw)) / self.tau**2 \
                    - 0.5*jnp.square(beta_0 / self.sigma_0)
                prior_pdf += jnp.sum(log_lam)
                prior_pdf -= jnp.sum(jnp.log1p(jnp.square(lam)))
                beta = beta_raw * lam
            else:
                beta = beta_raw
                prior_pdf = \
                    -0.5*jnp.sum(
                            jnp.square(beta)
                            / (jnp.exp(2*log_lam) * self.tau**2)) \
                    - 0.5*jnp.sum(log_lam) \
                    - 0.5*jnp.square(beta_0 / self.sigma_0)
                prior_pdf += jnp.sum(log_lam)
                prior_pdf -= jnp.sum(jnp.log1p(jnp.square(lam)))

            Xb = jnp.matmul(X, jnp.concatenate([beta_0.reshape(1), beta]))

            if self.likelihood == 'logistic':
                log_likelihood = self._logistic_likelihood(Xb)
            elif self.likelihood == 'gaussian':
                log_likelihood = self._gaussian_likelihood(Xb)
            else:
                log_likelihood = 0.

            return prior_pdf + log_likelihood

        return logpdf
