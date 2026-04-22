""" gaussian.py

Gaussian model.
"""

import logging


import numpy as np
import scipy.linalg
try:
    import jax.numpy as jnp
    from jax.scipy.linalg import solve_triangular
except ModuleNotFoundError:
    logging.warning("JAX not loaded.")


from .base import BaseModel


class Model(BaseModel):
    """
    Gaussian model.

    Arguments
    ---------
    mean : float or array
    cov : float or array
    """
    def __init__(self, dimension, mean=None, cov=None):
        super().__init__(dimension)

        if mean is not None:
            self.mean = np.asarray(mean)
        else:
            self.mean = np.array(0.)

        if cov is not None:
            self.cov = np.asarray(cov)
        else:
            self.cov = np.array(1.)

        if len(self.cov.shape) < 2:
            self.chol = np.sqrt(self.cov)
        else:
            self.chol = np.linalg.cholesky(self.cov)

    def get_logpdf(self):
        def logpdf(x):
            if len(self.chol.shape) < 2:
                lpdf = -0.5*jnp.sum(jnp.square((x-self.mean)/self.chol))
            else:
                lpdf = -0.5*jnp.sum(jnp.square(
                    solve_triangular(self.chol, x-self.mean, lower=True)))

            return lpdf

        return logpdf

    def normalize(self, x):
        if len(self.chol.shape) < 2:
            y = (x-self.mean) / self.chol
        else:
            y = scipy.linalg.solve_triangular(
                self.chol, (x-self.mean).T, lower=True).T

        return y

    def transform(self, x):
        if len(self.chol.shape) < 2:
            y = x * self.chol + self.mean
        else:
            y = np.matmul(self.chol, x.T).T + self.mean

        return y
