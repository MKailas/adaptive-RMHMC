""" prior.py

Prior definitions for GP hyperpriors.
"""

from functools import partial
import logging


try:
    import jax.numpy as jnp
    from jax import jit
except ModuleNotFoundError:
    logging.warning("JAX not loaded.")


def _log1pexp(x):
    return jnp.maximum(x, 0) + jnp.log1p(jnp.exp(-jnp.abs(x)))


class InverseGamma:
    """
    Inverse-gamma prior with log1pexp-transformed raw values.
    """
    def __init__(self, alpha, beta):
        self.alpha, self.beta = alpha, beta

    @partial(jit, static_argnums=(0, ))
    def __call__(self, x):
        y = _log1pexp(x)

        return -(self.alpha+1)*jnp.log(y) - self.beta / y \
            - _log1pexp(-x)


class HalfCauchy:
    """
    Half-Cauchy prior with log1pexp-transformed raw values.
    """
    def __init__(self, sigma):
        self.sigma = sigma

    @partial(jit, static_argnums=(0, ))
    def __call__(self, x):
        y = _log1pexp(x)

        return -jnp.log1p(jnp.square(y/self.sigma)) \
            - _log1pexp(-x)


class HalfNormal:
    """
    Half-normal prior with log1pexp-transformed raw values.
    """
    def __init__(self, sigma):
        self.sigma = sigma

    @partial(jit, static_argnums=(0, ))
    def __call__(self, x):
        y = _log1pexp(x)

        return -0.5*jnp.square(y/self.sigma) \
            - _log1pexp(-x)


class Exponential:
    """
    Exponential prior with log1pexp-transformed raw values.
    """
    def __init__(self, lam):
        self.lam = lam

    @partial(jit, static_argnums=(0, ))
    def __call__(self, x):
        y = _log1pexp(x)

        return -self.lam * y \
            - _log1pexp(-x)
