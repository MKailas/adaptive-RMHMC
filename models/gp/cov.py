""" cov.py

Covariance kernels for Gaussian processes.
"""

from functools import partial
import logging


import numpy as np
try:
    import jax.numpy as jnp
    from jax import jit
except ModuleNotFoundError:
    logging.warning("JAX not loaded.")


def _log1pexp(x):
    return jnp.maximum(x, 0) + jnp.log1p(jnp.exp(-jnp.abs(x)))


class SquaredExponential:
    """
    Squared exponential covariance kernel with log1pexp-transformed length
    scale and standard deviation.
    """
    def __init__(self):
        pass

    @partial(jit, static_argnums=(0, ))
    def __call__(self, x1, x2, hp):
        sigma_0, ls = _log1pexp(hp[0]), _log1pexp(hp[1])

        return sigma_0**2 \
            * jnp.exp(-jnp.sum(jnp.square(x1[:, None, :] - x2), axis=2)
                      / (2*ls**2))

    @partial(jit, static_argnums=(0, ))
    def diag(self, x, hp):
        sigma_0 = _log1pexp(hp[0])

        return jnp.full(x.shape[0], sigma_0**2)


class Exponential:
    """
    Exponential covariance kernel with log1pexp-transformed length scale and
    standard deviation.
    """
    def __init__(self, sigma_0=None, ls=None):
        pass

    @partial(jit, static_argnums=(0, ))
    def __call__(self, x1, x2, hp):
        sigma_0, ls = _log1pexp(hp[0]), _log1pexp(hp[1])

        dist_sq = jnp.sum(jnp.square(x1[:, None, :] - x2), axis=2)

        return sigma_0**2 \
            * jnp.exp(-jnp.sqrt(dist_sq + 1e-10) / ls)

    @partial(jit, static_argnums=(0, ))
    def diag(self, x, hp):
        sigma_0 = _log1pexp(hp[0])

        return jnp.full(x.shape[0], sigma_0**2)


class Matern32:
    """
    Matérn-3/2 covariance kernel with log1pexp-transformed length scale and
    standard deviation.
    """
    def __init__(self, sigma_0=None, ls=None):
        pass

    @partial(jit, static_argnums=(0, ))
    def __call__(self, x1, x2, hp):
        sigma_0, ls = _log1pexp(hp[0]), _log1pexp(hp[1])

        dist_sq = jnp.sum(jnp.square(x1[:, None, :] - x2), axis=2)

        return sigma_0**2 \
            * (1 + np.sqrt(3) * jnp.sqrt(dist_sq + 1e-10) / ls) \
            * jnp.exp(-np.sqrt(3) * jnp.sqrt(dist_sq + 1e-10) / ls)

    @partial(jit, static_argnums=(0, ))
    def diag(self, x, hp):
        sigma_0 = _log1pexp(hp[0])

        return jnp.full(x.shape[0], sigma_0**2)
