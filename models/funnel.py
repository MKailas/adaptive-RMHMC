""" funnel.py

Funnel model.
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
    Funnel model.

    Arguments
    ---------
    g_dim : int
    f_dim : int
    g_sigma : float
    f_sigma : float
    """
    def __init__(self, dimension, g_dim=1, f_dim=1, g_sigma=3., f_scale=0.5):
        super().__init__(dimension)

        self.g_dim, self.f_dim = g_dim, f_dim
        assert self.dimension >= self.g_dim + self.f_dim

        self.g_sigma, self.f_scale = g_sigma, f_scale

    def get_logpdf(self):
        g_id = slice(0, self.g_dim)
        f_id = slice(self.g_dim, self.g_dim+self.f_dim)
        e_id = slice(self.g_dim+self.f_dim, None)

        def logpdf(x):
            f_logpdf = -0.5*jnp.exp(-2*jnp.sum(x[g_id])*self.f_scale) \
                * jnp.sum(jnp.square(x[f_id])) \
                - self.f_dim*jnp.sum(x[g_id])*self.f_scale
            g_logpdf = -0.5*jnp.sum(jnp.square(x[g_id])) / self.g_sigma**2
            e_logpdf = -0.5*jnp.sum(jnp.square(x[e_id]))

            return f_logpdf + g_logpdf + e_logpdf

        return logpdf

    def normalize(self, x):
        g_id = slice(0, self.g_dim)
        f_id = slice(self.g_dim, self.g_dim+self.f_dim)

        y = np.copy(x)

        y[:, f_id] *= np.exp(
            -np.sum(x[:, g_id], axis=1, keepdims=True) * self.f_scale)
        y[:, g_id] /= self.g_sigma

        return y

    def transform(self, x):
        g_id = slice(0, self.g_dim)
        f_id = slice(self.g_dim, self.g_dim+self.f_dim)

        y = np.copy(x)

        y[:, g_id] *= self.g_sigma
        y[:, f_id] *= np.exp(
            np.sum(y[:, g_id], axis=1, keepdims=True) * self.f_scale)

        return y
