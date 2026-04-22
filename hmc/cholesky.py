""" cholesky.py

Rank-one update of Cholesky factor.
"""

from functools import partial


import numpy as np
import jax.numpy as jnp
from jax import jit
import jax.lax


@jit
def _chol_loop(carry, Hr):
    r, v, alpha, beta, sign = carry
    s = np.arange(Hr.shape[0])

    a = v[r] / Hr[r]
    alpha = (alpha[1], alpha[1] + sign * jnp.square(a))
    beta = (beta[1], jnp.sqrt(alpha[1]))

    v = jnp.where(s > r, v - a * Hr, v)
    Hr = Hr * (beta[1] / beta[0])
    b = sign * a / (beta[1] * beta[0])
    Hr = jnp.where(s > r, Hr + b * v, Hr)

    return (r+1, v, alpha, beta, sign), Hr


@jit
def chol_update(L, v, downdate=False):
    """
    Rank-one update of Cholesky factor L by the vector v.

    Arguments
    ---------
    L : array
        Lower triangular matrix.
    v : array
        Vector.
    downdate : bool

    Returns
    -------
    H : array
        Cholesky factor of L L.T +- v v.T.
    """
    alpha, beta = (0., 1.), (0., 1.)

    sign = jnp.where(downdate, -1., 1.)

    Lt = L.T
    _, Ht = jax.lax.scan(
        _chol_loop,
        (0, v, alpha, beta, sign),
        Lt)

    return Ht.T
