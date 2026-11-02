""" rnuts.py

NUTS and HMC with blocked variable metric via splitting integrator.
"""


import logging
from functools import partial


import numpy as np
import jax.numpy as jnp
from jax import jit
import jax.lax


from .hmc import HMC, NUTS, MassAdaptationMixin


def logsumexp(x, y):
    """
    Numerically stable binary log-sum-exp.

    Computes log(exp(x) + exp(y)) element-wise.

    Arguments
    ---------
    x : array
    y : array

    Returns
    -------
    out : array
    """
    max_xy = jnp.maximum(x, y)
    min_xy = jnp.minimum(x, y)

    return max_xy + jnp.log1p(jnp.exp(min_xy-max_xy))


class BaseRMHMC(MassAdaptationMixin):
    """
    Base class for HMC with a blocked position-dependent metric.

    Implements a symmetric splitting integrator for Hamiltonians with a
    position-dependent kinetic energy (as in RMHMC). Each mass block is
    classified as either "Riemannian" (its mass depends on other coordinates)
    or "Euclidean" (position-independent metric). The integrator interleaves
    half-steps for these two types and includes the log-determinant correction
    to the augmented log-density.

    Arguments
    ---------
    block_dependence : list or None
        List of index arrays, one per mass block, specifying which coordinates
        the metric of that block depends on. A None entry marks the block as
        Euclidean (position-independent). If block_dependence is None, all
        blocks are treated as Euclidean.
    """
    def __init__(self,
                 *args,
                 block_dependence=None,
                 **kwargs):
        super().__init__(*args, **kwargs)

        assert len(self.mass_blocks) > 1

        if block_dependence is None:
            self.block_dependence = [None
                                     for b_id in range(len(self.mass_blocks))]
        else:
            assert len(block_dependence) == len(self.mass_blocks)
            self.block_dependence = block_dependence

    @partial(jit, static_argnums=(0, ))
    def aug_logpdf(self, q, p, aux):
        try:
            q_logpdf = self.logpdf(q)
        except TypeError:
            q_logpdf = self.logpdf(q, *aux["logpdf_args"])

        p_logpdf = sum(
            [-0.5*jnp.sum(p[dims] * self._mass_inv_mul(p[dims], q, b_id, aux))
             for b_id, dims in enumerate(self.mass_blocks)])
        for b_id, dims in enumerate(self.mass_blocks):
            try:
                p_logpdf -= 0.5 * self._mass_logdet(q, b_id, aux)
            except AttributeError:
                pass

        return q_logpdf + p_logpdf

    @partial(jit, static_argnums=(0, ))
    def _grad_logdet_update(self, q, p, aux):
        step = aux["step"]

        pp = p
        for b_id, dims in enumerate(self.mass_blocks):
            try:
                dimsp = self.block_dependence[b_id]
                if dimsp is None: raise TypeError
                pn = pp[dimsp] \
                    - 0.25 * step * self._grad_mass_logdet(q, b_id, aux)
                pp = pp.at[dimsp].set(pn)
            except TypeError:
                pass

        return pp

    @partial(jit, static_argnums=(0, 3))
    def _step_riemannian(self, q, p, b_id, aux):
        step = aux["step"]

        dims = self.mass_blocks[b_id]
        dimsp = self.block_dependence[b_id]
        if dimsp is None: raise TypeError

        qq = q[dims]
        pp = p[dims]
        pn = p[dimsp]

        mip = self._mass_inv_mul(pp, q, b_id, aux)

        qq = q[dims] + 0.5 * step * mip
        pn = pn - 0.5 * step * self._grad_kinetic(q, p, b_id, aux)

        return qq, pn

    @partial(jit, static_argnums=(0, 3))
    def _step_lin(self, q, p, b_id, aux):
        step = aux["step"]

        qq = q + 0.5 * step * self._mass_inv_mul(p, q, b_id, aux)

        return qq, p

    @partial(jit, static_argnums=(0, ))
    def _step(self, q, p, g, aux):
        step = aux["step"]

        qq = q
        pp = p + 0.5 * step * g

        # Update momenta by log-det
        pp = self._grad_logdet_update(qq, pp, aux)

        # Nested momentum Hamiltonian updates
        block_list = list(enumerate(self.mass_blocks))[::-1]
        block_list += list(enumerate(self.mass_blocks))
        for b_id, dims in block_list:
            try:
                dimsp = self.block_dependence[b_id]
                if dimsp is None: raise TypeError
                qn, pn = self._step_riemannian(qq, pp, b_id, aux)
                qq = qq.at[dims].set(qn)
                pp = pp.at[dimsp].set(pn)
            except TypeError:
                qn, pn = self._step_lin(qq[dims], pp[dims], b_id, aux)
                qq = qq.at[dims].set(qn)

        # Update momenta by log-det
        pp = self._grad_logdet_update(qq, pp, aux)

        try:
            gg = self.d_logpdf(qq)
        except TypeError:
            gg = self.d_logpdf(qq, *aux["logpdf_args"])
        pp = pp + 0.5 * step * gg

        return qq, pp, gg

    def _get_sample(self, q, aux):
        p = jnp.zeros(q.shape)
        for b_id, dims in enumerate(self.mass_blocks):
            xi = aux["xi"][dims]
            p = p.at[dims].set(self._mass_chol_mul(xi, q, b_id, aux))

        smp, aux, stat = self._integrate(q, p, aux)

        return smp, aux, stat


class RMHMC(BaseRMHMC, HMC):
    """
    Riemannian Manifold HMC with a fixed trajectory length.

    Combines the position-dependent splitting integrator of BaseRMHMC with
    the fixed number of leapfrog steps of HMC.
    """
    _get_sample = jit(BaseRMHMC._get_sample, static_argnums=(0, ))


class RMNUTS(BaseRMHMC, NUTS):
    """
    Riemannian Manifold NUTS.

    Combines the position-dependent splitting integrator of BaseRMHMC with
    the adaptive trajectory length of NUTS.
    """
    pass


class LogLinearHessianAdaptationMixin(MassAdaptationMixin):
    """
    Adapts a diagonal position-dependent mass matrix with a log-linear model.

    The log-mass for coordinate i in an adapted block is an affine function
    of the conditioning coordinates dimsp (given by block_dependence):

        log m_i(q) = beta[i, 0] + beta[i, 1:] @ q[dimsp]

    With mass_constant_term=True, an additive baseline is included so that
    the mass is bounded away from zero regardless of q:

        m_i(q) = exp(beta[i, 0] + beta[i, 1:] @ q[dimsp]) + exp(beta_c[i])

    The coefficient matrix beta (and optionally beta_c) is adapted online
    using a stochastic gradient step on the log-density gradient.

    Arguments
    ---------
    diag_loglinear_adapt_blocks : list of bool
        Indicates which mass blocks to adapt with the log-linear model.
    mass_constant_term : list of bool or None
        Whether to include a constant baseline term for each block. Default
        is False for all blocks.
    grad_mean : list of bool or None
        Whether to center gradient observations by a running mean before
        the adaptation update for each block. Default is False for all blocks.
    grad_clip : list of float or None
        Target clipping rate (fraction of gradient observations to clip) for
        each block. None disables clipping.
    """
    def __init__(self,
                 *args,
                 diag_loglinear_adapt_blocks=None,
                 mass_constant_term=None,
                 grad_mean=None, grad_clip=None,
                 **kwargs):
        super().__init__(*args, **kwargs)

        assert len(diag_loglinear_adapt_blocks) == len(self.mass_blocks)

        for b_id, dlab in enumerate(diag_loglinear_adapt_blocks):
            if dlab:
                self.mass_adapt_blocks[b_id] = "diag_loglinear"

                if len(self.mass_inv[b_id].shape) > 1:
                    self.mass_inv[b_id] = np.diag(self.mass_inv[b_id])
                    logging.warning(
                        "Discarding nondiagonal inverse mass in block {}".
                        format(b_id))
                elif len(self.mass_inv[b_id].shape) < 1:
                    self.mass_inv[b_id] = \
                        np.full(len(self.mass_blocks[b_id]),
                                self.mass_inv[b_id])

        if mass_constant_term is None:
            self.mass_constant_term = [False for mab in self.mass_adapt_blocks]
        else:
            self.mass_constant_term = mass_constant_term
            assert len(mass_constant_term) == len(self.mass_blocks)

        if grad_mean is None:
            self.grad_mean = [False for mab in self.mass_adapt_blocks]
        else:
            self.grad_mean = grad_mean
            assert len(grad_mean) == len(self.mass_blocks)

        if grad_clip is None:
            self.grad_clip = [False for mab in self.mass_adapt_blocks]
        else:
            self.grad_clip = grad_clip
            assert len(grad_clip) == len(self.mass_blocks)

    @partial(jit, static_argnums=(0, 2))
    def _mass_logdet(self, q, b_id, aux):
        if self.mass_adapt_blocks[b_id] == "diag_loglinear":
            dimsp = self.block_dependence[b_id]
            if dimsp is None: raise TypeError
            beta = aux["mass_coefficient_"+str(b_id)]
            bq = beta[:, 0] + jnp.matmul(beta[:, 1:], q[dimsp])

            if self.mass_constant_term[b_id]:
                beta_c = aux["mass_constant_"+str(b_id)]
                return jnp.sum(logsumexp(bq, beta_c))
            else:
                return jnp.sum(bq)

        return super()._mass_logdet(q, b_id, aux)

    @partial(jit, static_argnums=(0, 2))
    def _grad_mass_logdet(self, q, b_id, aux):
        if self.mass_adapt_blocks[b_id] == "diag_loglinear":
            beta = aux["mass_coefficient_"+str(b_id)]

            if self.mass_constant_term[b_id]:
                dimsp = self.block_dependence[b_id]
                if dimsp is None: raise TypeError
                beta_c = aux["mass_constant_"+str(b_id)]

                bq = beta[:, 0] + jnp.matmul(beta[:, 1:], q[dimsp])
                m_1, m_2 = jnp.exp(bq), jnp.exp(beta_c)
                m = m_1 + m_2

                return jnp.sum(m_1[:, None] * beta[:, 1:] / m[:, None], axis=0)
            else:
                return jnp.sum(beta[:, 1:], axis=0)

        return super()._grad_mass_logdet(q, b_id, aux)

    @partial(jit, static_argnums=(0, 3))
    def _grad_kinetic(self, q, p, b_id, aux):
        if self.mass_adapt_blocks[b_id] == "diag_loglinear":
            dims = self.mass_blocks[b_id]
            beta = aux["mass_coefficient_"+str(b_id)]
            pp = p[dims]

            if self.mass_constant_term[b_id]:
                dimsp = self.block_dependence[b_id]
                if dimsp is None: raise TypeError
                beta_c = aux["mass_constant_"+str(b_id)]

                bq = beta[:, 0] + jnp.matmul(beta[:, 1:], q[dimsp])
                m_1, m_2 = jnp.exp(bq), jnp.exp(beta_c)
                m = m_1 + m_2

                return -0.5 * jnp.sum(
                    pp[:, None] * (m_1/m)[:, None] * beta[:, 1:]
                    / m[:, None] * pp[:, None], axis=0)
            else:
                mip = self._mass_inv_mul(pp, q, b_id, aux)
                return -0.5 * jnp.sum(
                    pp[:, None] * beta[:, 1:] * mip[:, None], axis=0)

        return super()._grad_kinetic(q, p, b_id, aux)

    @partial(jit, static_argnums=(0, 3))
    def _mass_chol_mul(self, v, q, b_id, aux):
        try:
            dimsp = self.block_dependence[b_id]
            if dimsp is None: raise TypeError
            beta = aux["mass_coefficient_"+str(b_id)]

            bq = beta[:, 0] + jnp.matmul(beta[:, 1:], q[dimsp])

            if self.mass_constant_term[b_id]:
                beta_c = aux["mass_constant_"+str(b_id)]
                m_1, m_2 = jnp.exp(bq), jnp.exp(beta_c)
                m = m_1 + m_2
                lv = jnp.sqrt(m) * v
            else:
                lv = jnp.exp(0.5 * bq) * v

            return lv
        except KeyError:
            return super()._mass_chol_mul(v, q, b_id, aux)
        except TypeError:
            return super()._mass_chol_mul(v, b_id, aux)

    @partial(jit, static_argnums=(0, 3))
    def _mass_inv_mul(self, v, q, b_id, aux):
        try:
            dimsp = self.block_dependence[b_id]
            if dimsp is None: raise TypeError
            beta = aux["mass_coefficient_"+str(b_id)]

            bq = beta[:, 0] + jnp.matmul(beta[:, 1:], q[dimsp])

            if self.mass_constant_term[b_id]:
                beta_c = aux["mass_constant_"+str(b_id)]
                m_1, m_2 = jnp.exp(bq), jnp.exp(beta_c)
                m = m_1 + m_2
                miv = v / m
            else:
                miv = jnp.exp(-bq) * v

            return miv
        except KeyError:
            return super()._mass_inv_mul(v, q, b_id, aux)
        except TypeError:
            return super()._mass_inv_mul(v, b_id, aux)

    @partial(jit, static_argnums=(0, 3))
    def _mass_inv_cholT_mul(self, v, q, b_id, aux):
        try:
            dimsp = self.block_dependence[b_id]
            if dimsp is None: raise TypeError
            beta = aux["mass_coefficient_"+str(b_id)]

            bq = beta[:, 0] + jnp.matmul(beta[:, 1:], q[dimsp])

            if self.mass_constant_term[b_id]:
                beta_c = aux["mass_constant_"+str(b_id)]
                m_1, m_2 = jnp.exp(bq), jnp.exp(beta_c)
                m = m_1 + m_2
                miv = v / jnp.sqrt(m)
            else:
                miv = jnp.exp(-0.5*bq) * v

            return miv
        except KeyError:
            return super()._mass_inv_cholT_mul(v, q, b_id, aux)
        except TypeError:
            return super()._mass_inv_cholT_mul(v, b_id, aux)

    @partial(jit, static_argnums=(0, ))
    def _adapt(self, n, smp, aux, stat):
        smp, aux, stat = super()._adapt(n, smp, aux, stat)

        for b_id in [bb for bb, mab
                     in enumerate(self.mass_adapt_blocks)
                     if mab == "diag_loglinear"]:
            eta = self.alpha_mass[b_id] \
                * jnp.power(self.n_0[b_id]+n, -self.kappa_mass[b_id])

            q = smp

            g = aux["grad"][self.mass_blocks[b_id]]
            if self.grad_mean[b_id]:
                gg = g - aux["grad_mean_"+str(b_id)]
            else:
                gg = g

            if self.grad_clip[b_id] is not None:
                if self.polyak[b_id]:
                    beta = aux["mass_coefficient_est_"+str(b_id)]
                else:
                    beta = aux["mass_coefficient_"+str(b_id)]

                dimsp = self.block_dependence[b_id]
                if dimsp is None: raise TypeError

                bq = beta[:, 0] + jnp.matmul(beta[:, 1:], q[dimsp])
                if self.mass_constant_term[b_id]:
                    beta_c = aux["mass_constant_"+str(b_id)]
                    m_1, m_2 = jnp.exp(bq), jnp.exp(beta_c)
                    m = m_1 + m_2
                    m_sqrt = jnp.sqrt(m)
                else:
                    m_sqrt = jnp.exp(0.5*bq)

                A = aux["A_"+str(b_id)]
                lig = gg / m_sqrt
                clip = jnp.abs(lig) > A
                gg = jnp.minimum(gg, A*m_sqrt)
                gg = jnp.maximum(gg, -A*m_sqrt)
                dx = eta * (self.grad_clip[b_id] - jnp.where(clip, 1., 0.))
                aux["A_"+str(b_id)] = jnp.exp(jnp.log(A) - dx)

                stat["clip_"+str(b_id)] = clip
                stat["A_"+str(b_id)] = A

            dimsp = self.block_dependence[b_id]
            if dimsp is None: raise TypeError

            if self.polyak[b_id]:
                beta = aux["mass_coefficient_est_"+str(b_id)]
                if self.mass_constant_term[b_id]:
                    beta_c = aux["mass_constant_est_"+str(b_id)]
            else:
                beta = aux["mass_coefficient_"+str(b_id)]
                if self.mass_constant_term[b_id]:
                    beta_c = aux["mass_constant_"+str(b_id)]

            bq = beta[:, 0] + jnp.matmul(beta[:, 1:], q[dimsp])
            if self.mass_constant_term[b_id]:
                m_1, m_2 = jnp.exp(bq), jnp.exp(beta_c)
                m = m_1 + m_2
            else:
                m = jnp.exp(bq)

            if self.mass_constant_term[b_id]:
                if self.mass_adapt_method == "lsq":
                    dbeta_0 = eta * (m - jnp.square(gg)) * m_1
                    dbeta_c = eta * (m - jnp.square(gg)) * m_2
                elif self.mass_adapt_method == "chisq":
                    m1pm = 1 / (1 + jnp.exp(beta_c - bq))
                    m2pm = 1 / (1 + jnp.exp(bq - beta_c))
                    dbeta_0 = \
                        eta * (-jnp.square(gg) / m + 1) * m1pm
                    dbeta_c = \
                        eta * (-jnp.square(gg) / m + 1) * m2pm
                dbeta_A = dbeta_0[:, None] * q[dimsp]
            else:
                if self.mass_adapt_method == "lsq":
                    dbeta_0 = eta * (m - jnp.square(gg)) * m
                elif self.mass_adapt_method == "proj":
                    m_new = (1-eta) * m + eta * jnp.square(gg)
                    dbeta_0 = (bq - jnp.log(m_new)) / (1 + jnp.square(q[dimsp]))
                elif self.mass_adapt_method == "chisq":
                    dbeta_0 = eta * (-jnp.square(gg) / m + 1)
                dbeta_A = dbeta_0[:, None] * q[dimsp]

            beta = beta.at[:, 0].set(beta[:, 0] - dbeta_0)
            beta = beta.at[:, 1:].set(beta[:, 1:] - dbeta_A)
            if self.mass_constant_term[b_id]:
                beta_c = beta_c - dbeta_c

            if self.polyak[b_id]:
                aux["mass_coefficient_est_"+str(b_id)] = beta
                aux["mass_coefficient_"+str(b_id)] = \
                    (1-eta) * aux["mass_coefficient_"+str(b_id)] \
                    + eta * aux["mass_coefficient_est_"+str(b_id)]
                if self.mass_constant_term[b_id]:
                    aux["mass_constant_est_"+str(b_id)] = beta_c
                    aux["mass_constant_"+str(b_id)] = \
                        (1-eta) * aux["mass_constant_"+str(b_id)] \
                        + eta * aux["mass_constant_est_"+str(b_id)]
            else:
                aux["mass_coefficient_"+str(b_id)] = beta
                if self.mass_constant_term[b_id]:
                    aux["mass_constant_"+str(b_id)] = beta_c

            if self.grad_mean[b_id]:
                aux["grad_mean_"+str(b_id)] = \
                    (1-eta)*aux["grad_mean_"+str(b_id)] + eta*g

        return smp, aux, stat

    def _initialize_auxiliaries(self, N, burnin, key, initial_sample):
        auxiliary_variables = \
            super()._initialize_auxiliaries(N, burnin, key, initial_sample)

        for b_id, dimsp in [(b_id, dimsp)
                            for b_id, dimsp in enumerate(self.block_dependence)
                            if self.mass_adapt_blocks[b_id] == "diag_loglinear"]:
            dims = self.mass_blocks[b_id]
            beta = np.zeros((len(dims), 1+len(dimsp)))
            beta[:, 0] = -np.log(self.mass_inv[b_id])
            auxiliary_variables["mass_coefficient_"+str(b_id)] = beta

            if self.mass_constant_term[b_id]:
                auxiliary_variables["mass_coefficient_"+str(b_id)][:, 0] = \
                    beta[:, 0] - np.log(2)
                auxiliary_variables["mass_constant_"+str(b_id)] = \
                    beta[:, 0] - np.log(2)

            if self.grad_mean[b_id]:
                auxiliary_variables["grad_mean_"+str(b_id)] = \
                    auxiliary_variables["grad"][self.mass_blocks[b_id]]
            if self.polyak[b_id]:
                auxiliary_variables["mass_coefficient_est_"+str(b_id)] = \
                    auxiliary_variables["mass_coefficient_"+str(b_id)]
                if self.mass_constant_term[b_id]:
                    auxiliary_variables["mass_constant_est_"+str(b_id)] = \
                        auxiliary_variables["mass_constant_"+str(b_id)]
            if self.grad_clip[b_id] is not None:
                auxiliary_variables["A_"+str(b_id)] = \
                    np.full(len(dims), 1.)

        return auxiliary_variables


class SparseLogLinearHessianAdaptationMixin(MassAdaptationMixin):
    """
    Adapts a diagonal position-dependent mass matrix with a sparse log-linear
    model.

    A restricted form of LogLinearHessianAdaptationMixin where each coordinate
    i in an adapted block depends on exactly one conditioning coordinate,
    with a one-to-one pairing between dims and dimsp:

        log m_i(q) = beta[i, 0] + beta[i, 1] * q[dimsp[i]]

    This requires dims and dimsp to have the same length, and works better
    than the full log-linear model when the dimension is large and the
    sparsity structure of the model is respected.

    Arguments
    ---------
    sparse_loglinear_adapt_blocks : list of bool
        Indicates which mass blocks to adapt with the sparse log-linear model.
    mass_constant_term : list of bool or None
        Whether to include a constant baseline term for each block. Default
        is False for all blocks.
    grad_mean : list of bool or None
        Whether to center gradient observations by a running mean before
        the adaptation update for each block. Default is False for all blocks.
    grad_clip : list of float or None
        Target clipping rate (fraction of gradient observations to clip) for
        each block. None disables clipping.
    """
    def __init__(self,
                 *args,
                 sparse_loglinear_adapt_blocks=None,
                 shared_weight=None,
                 mass_constant_term=None,
                 shared_constant=None,
                 grad_mean=None, grad_clip=None,
                 **kwargs):
        super().__init__(*args, **kwargs)

        assert len(sparse_loglinear_adapt_blocks) == len(self.mass_blocks)

        for b_id, slab in enumerate(sparse_loglinear_adapt_blocks):
            if slab:
                self.mass_adapt_blocks[b_id] = "sparse_loglinear"

                if len(self.mass_inv[b_id].shape) > 1:
                    self.mass_inv[b_id] = np.diag(self.mass_inv[b_id])
                    logging.warning(
                        "Discarding nondiagonal inverse mass in block {}".
                        format(b_id))
                elif len(self.mass_inv[b_id].shape) < 1:
                    self.mass_inv[b_id] = \
                        np.full(len(self.mass_blocks[b_id]),
                                self.mass_inv[b_id])

        if mass_constant_term is None:
            self.mass_constant_term = [False for mab in self.mass_adapt_blocks]
        else:
            self.mass_constant_term = mass_constant_term
            assert len(mass_constant_term) == len(self.mass_blocks)

        if shared_weight is None:
            self.shared_weight = [False for mab in self.mass_adapt_blocks]
        else:
            self.shared_weight = shared_weight
            assert len(shared_weight) == len(self.mass_blocks)

        if shared_constant is None:
            self.shared_constant = [False for mab in self.mass_adapt_blocks]
        else:
            self.shared_constant = shared_constant
            assert len(shared_constant) == len(self.mass_blocks)

        if grad_mean is None:
            self.grad_mean = [False for mab in self.mass_adapt_blocks]
        else:
            self.grad_mean = grad_mean
            assert len(grad_mean) == len(self.mass_blocks)

        if grad_clip is None:
            self.grad_clip = [False for mab in self.mass_adapt_blocks]
        else:
            self.grad_clip = grad_clip
            assert len(grad_clip) == len(self.mass_blocks)

    @partial(jit, static_argnums=(0, 2))
    def _mass_logdet(self, q, b_id, aux):
        if self.mass_adapt_blocks[b_id] == "sparse_loglinear":
            dimsp = self.block_dependence[b_id]
            if dimsp is None: raise TypeError
            beta = aux["sparse_mass_coefficient_"+str(b_id)]
            bq = beta[:, 0] + beta[:, 1] * q[dimsp]

            if self.mass_constant_term[b_id]:
                beta_c = aux["mass_constant_"+str(b_id)]
                return jnp.sum(logsumexp(bq, beta_c))
            else:
                return jnp.sum(bq)

        return super()._mass_logdet(q, b_id, aux)

    @partial(jit, static_argnums=(0, 2))
    def _grad_mass_logdet(self, q, b_id, aux):
        if self.mass_adapt_blocks[b_id] == "sparse_loglinear":
            beta = aux["sparse_mass_coefficient_"+str(b_id)]

            if self.mass_constant_term[b_id]:
                dimsp = self.block_dependence[b_id]
                if dimsp is None: raise TypeError
                beta_c = aux["mass_constant_"+str(b_id)]

                bq = beta[:, 0] + beta[:, 1] * q[dimsp]
                m_1, m_2 = jnp.exp(bq), jnp.exp(beta_c)
                m = m_1 + m_2

                return m_1 * beta[:, 1] / m
            else:
                return beta[:, 1]

        return super()._grad_mass_logdet(q, b_id, aux)

    @partial(jit, static_argnums=(0, 3))
    def _grad_kinetic(self, q, p, b_id, aux):
        if self.mass_adapt_blocks[b_id] == "sparse_loglinear":
            dims = self.mass_blocks[b_id]
            beta = aux["sparse_mass_coefficient_"+str(b_id)]
            pp = p[dims]

            if self.mass_constant_term[b_id]:
                dimsp = self.block_dependence[b_id]
                if dimsp is None: raise TypeError
                beta_c = aux["mass_constant_"+str(b_id)]

                bq = beta[:, 0] + beta[:, 1] * q[dimsp]
                m_1, m_2 = jnp.exp(bq), jnp.exp(beta_c)
                m = m_1 + m_2

                return -0.5 * pp * (m_1/m) * beta[:, 1] / m * pp
            else:
                mip = self._mass_inv_mul(pp, q, b_id, aux)
                return -0.5 * pp * beta[:, 1] * mip

        return super()._grad_kinetic(q, p, b_id, aux)

    @partial(jit, static_argnums=(0, 3))
    def _mass_chol_mul(self, v, q, b_id, aux):
        try:
            dimsp = self.block_dependence[b_id]
            if dimsp is None: raise TypeError
            beta = aux["sparse_mass_coefficient_"+str(b_id)]

            bq = beta[:, 0] + beta[:, 1] * q[dimsp]

            if self.mass_constant_term[b_id]:
                beta_c = aux["mass_constant_"+str(b_id)]
                m_1, m_2 = jnp.exp(bq), jnp.exp(beta_c)
                m = m_1 + m_2
                lv = jnp.sqrt(m) * v
            else:
                lv = jnp.exp(0.5 * bq) * v

            return lv
        except KeyError:
            return super()._mass_chol_mul(v, q, b_id, aux)
        except TypeError:
            return super()._mass_chol_mul(v, b_id, aux)

    @partial(jit, static_argnums=(0, 3))
    def _mass_inv_mul(self, v, q, b_id, aux):
        try:
            dimsp = self.block_dependence[b_id]
            if dimsp is None: raise TypeError
            beta = aux["sparse_mass_coefficient_"+str(b_id)]

            bq = beta[:, 0] + beta[:, 1] * q[dimsp]

            if self.mass_constant_term[b_id]:
                beta_c = aux["mass_constant_"+str(b_id)]
                m_1, m_2 = jnp.exp(bq), jnp.exp(beta_c)
                m = m_1 + m_2
                miv = v / m
            else:
                miv = jnp.exp(-bq) * v

            return miv
        except KeyError:
            return super()._mass_inv_mul(v, q, b_id, aux)
        except TypeError:
            return super()._mass_inv_mul(v, b_id, aux)

    @partial(jit, static_argnums=(0, 3))
    def _mass_inv_cholT_mul(self, v, q, b_id, aux):
        try:
            dimsp = self.block_dependence[b_id]
            if dimsp is None: raise TypeError
            beta = aux["sparse_mass_coefficient_"+str(b_id)]

            bq = beta[:, 0] + beta[:, 1] * q[dimsp]

            if self.mass_constant_term[b_id]:
                beta_c = aux["mass_constant_"+str(b_id)]
                m_1, m_2 = jnp.exp(bq), jnp.exp(beta_c)
                m = m_1 + m_2
                miv = v / jnp.sqrt(m)
            else:
                miv = jnp.exp(-0.5*bq) * v

            return miv
        except KeyError:
            return super()._mass_inv_cholT_mul(v, q, b_id, aux)
        except TypeError:
            return super()._mass_inv_cholT_mul(v, b_id, aux)

    @partial(jit, static_argnums=(0, ))
    def _adapt(self, n, smp, aux, stat):
        smp, aux, stat = super()._adapt(n, smp, aux, stat)

        for b_id in [bb for bb, mab
                     in enumerate(self.mass_adapt_blocks)
                     if mab == "sparse_loglinear"]:
            eta = self.alpha_mass[b_id] \
                * jnp.power(self.n_0[b_id]+n, -self.kappa_mass[b_id])

            q = smp

            g = aux["grad"][self.mass_blocks[b_id]]
            if self.grad_mean[b_id]:
                gg = g - aux["grad_mean_"+str(b_id)]
            else:
                gg = g

            if self.grad_clip[b_id] is not None:
                if self.polyak[b_id]:
                    beta = aux["sparse_mass_coefficient_est_"+str(b_id)]
                else:
                    beta = aux["sparse_mass_coefficient_"+str(b_id)]

                dimsp = self.block_dependence[b_id]
                if dimsp is None: raise TypeError

                bq = beta[:, 0] + beta[:, 1] * q[dimsp]
                if self.mass_constant_term[b_id]:
                    beta_c = aux["mass_constant_"+str(b_id)]
                    m_1, m_2 = jnp.exp(bq), jnp.exp(beta_c)
                    m = m_1 + m_2
                    m_sqrt = jnp.sqrt(m)
                else:
                    m_sqrt = jnp.exp(0.5*bq)

                A = aux["A_"+str(b_id)]
                lig = gg / m_sqrt
                clip = jnp.abs(lig) > A
                gg = jnp.minimum(gg, A*m_sqrt)
                gg = jnp.maximum(gg, -A*m_sqrt)
                dx = eta * (self.grad_clip[b_id] - jnp.where(clip, 1., 0.))
                aux["A_"+str(b_id)] = jnp.exp(jnp.log(A) - dx)

                stat["clip_"+str(b_id)] = clip
                stat["A_"+str(b_id)] = A

            dimsp = self.block_dependence[b_id]
            if dimsp is None: raise TypeError

            if self.polyak[b_id]:
                beta = aux["sparse_mass_coefficient_est_"+str(b_id)]
                if self.mass_constant_term[b_id]:
                    beta_c = aux["mass_constant_est_"+str(b_id)]
            else:
                beta = aux["sparse_mass_coefficient_"+str(b_id)]
                if self.mass_constant_term[b_id]:
                    beta_c = aux["mass_constant_"+str(b_id)]

            bq = beta[:, 0] + beta[:, 1] * q[dimsp]
            if self.mass_constant_term[b_id]:
                m_1, m_2 = jnp.exp(bq), jnp.exp(beta_c)
                m = m_1 + m_2
            else:
                m = jnp.exp(bq)

            if self.mass_constant_term[b_id]:
                if self.mass_adapt_method == "lsq":
                    dbeta_0 = eta * (m - jnp.square(gg)) * m_1
                    dbeta_c = eta * (m - jnp.square(gg)) * m_2
                elif self.mass_adapt_method == "chisq":
                    m1pm = 1 / (1 + jnp.exp(beta_c - bq))
                    m2pm = 1 / (1 + jnp.exp(bq - beta_c))
                    dbeta_0 = \
                        eta * (-jnp.square(gg) / m + 1) * m1pm
                    dbeta_c = \
                        eta * (-jnp.square(gg) / m + 1) * m2pm
                dbeta_A = dbeta_0 * q[dimsp]
            else:
                if self.mass_adapt_method == "lsq":
                    dbeta_0 = eta * (m - jnp.square(gg)) * m
                elif self.mass_adapt_method == "proj":
                    m_new = (1-eta) * m + eta * jnp.square(gg)
                    dbeta_0 = (bq - jnp.log(m_new)) / (1 + jnp.square(q[dimsp]))
                elif self.mass_adapt_method == "chisq":
                    dbeta_0 = eta * (-jnp.square(gg) / m + 1)
                dbeta_A = dbeta_0 * q[dimsp]

            if self.shared_weight[b_id]:
                sqrt_d = np.sqrt(dbeta_0.shape[0])
                beta = beta.at[:, 0].set(beta[:, 0] - jnp.sum(dbeta_0)/sqrt_d)
                beta = beta.at[:, 1].set(beta[:, 1] - jnp.sum(dbeta_A)/sqrt_d)
            else:
                beta = beta.at[:, 0].set(beta[:, 0] - dbeta_0)
                beta = beta.at[:, 1].set(beta[:, 1] - dbeta_A)
            if self.mass_constant_term[b_id]:
                if self.shared_constant[b_id]:
                    sqrt_d = np.sqrt(dbeta_0.shape[0])
                    beta_c = beta_c - jnp.sum(dbeta_c)/sqrt_d
                else:
                    beta_c = beta_c - dbeta_c

            if self.polyak[b_id]:
                aux["sparse_mass_coefficient_est_"+str(b_id)] = beta
                aux["sparse_mass_coefficient_"+str(b_id)] = \
                    (1-eta) * aux["sparse_mass_coefficient_"+str(b_id)] \
                    + eta * aux["sparse_mass_coefficient_est_"+str(b_id)]
                if self.mass_constant_term[b_id]:
                    aux["mass_constant_est_"+str(b_id)] = beta_c
                    aux["mass_constant_"+str(b_id)] = \
                        (1-eta) * aux["mass_constant_"+str(b_id)] \
                        + eta * aux["mass_constant_est_"+str(b_id)]
            else:
                aux["sparse_mass_coefficient_"+str(b_id)] = beta
                if self.mass_constant_term[b_id]:
                    aux["mass_constant_"+str(b_id)] = beta_c

            if self.grad_mean[b_id]:
                aux["grad_mean_"+str(b_id)] = \
                    (1-eta)*aux["grad_mean_"+str(b_id)] + eta*g

        return smp, aux, stat

    def _initialize_auxiliaries(self, N, burnin, key, initial_sample):
        auxiliary_variables = \
            super()._initialize_auxiliaries(N, burnin, key, initial_sample)

        for b_id, dimsp in [(b_id, dimsp)
                            for b_id, dimsp in enumerate(self.block_dependence)
                            if self.mass_adapt_blocks[b_id] == "sparse_loglinear"]:
            dims = self.mass_blocks[b_id]
            assert dims.shape[0] == dimsp.shape[0]
            beta = np.zeros((len(dims), 2))
            beta[:, 0] = -np.log(self.mass_inv[b_id])

            auxiliary_variables["sparse_mass_coefficient_"+str(b_id)] = beta

            if self.mass_constant_term[b_id]:
                auxiliary_variables["sparse_mass_coefficient_"+str(b_id)][:, 0] = \
                    beta[:, 0] - np.log(2)
                auxiliary_variables["mass_constant_"+str(b_id)] = \
                    beta[:, 0] - np.log(2)

            if self.grad_mean[b_id]:
                auxiliary_variables["grad_mean_"+str(b_id)] = \
                    auxiliary_variables["grad"][self.mass_blocks[b_id]]
            if self.polyak[b_id]:
                auxiliary_variables["sparse_mass_coefficient_est_"+str(b_id)] = \
                    auxiliary_variables["sparse_mass_coefficient_"+str(b_id)]
                if self.mass_constant_term[b_id]:
                    auxiliary_variables["mass_constant_est_"+str(b_id)] = \
                        auxiliary_variables["mass_constant_"+str(b_id)]
            if self.grad_clip[b_id] is not None:
                auxiliary_variables["A_"+str(b_id)] = \
                    np.full(len(dims), 1.)

        return auxiliary_variables


class GeneralizedUTurnMixin:
    """
    Replaces the standard NUTS U-turn criterion with the generalized criterion.

    See Betancourt (2017), "A Conceptual Introduction to Hamiltonian Monte
    Carlo", arXiv:1701.02434, Section 4.2.
    """
    @partial(jit, static_argnums=(0, ))
    def _compute_p_sharp(self, q, p, aux):
        p_sharp = jnp.zeros(q.shape)

        for b_id, dims in enumerate(self.mass_blocks):
            _, pn = jax.lax.scan(
                lambda c, qp:
                    (c, self._mass_inv_mul(qp[1], qp[0], b_id, aux)),
                None,
                (q, p[:, dims]))
            p_sharp = p_sharp.at[:, dims].set(pn)

        return p_sharp

    @partial(jit, static_argnums=(0, ))
    def _check_uturn(self, p, p_sharp_cumsum, level):
        T = p.shape[0]
        step = 2**level

        t, uturn = jax.lax.while_loop(
            lambda t_u: jnp.logical_and(t_u[0] < T, ~t_u[1]),
            lambda t_u:
                (t_u[0] + step,
                 jnp.logical_or(
                     jnp.sum(
                         (p_sharp_cumsum[t_u[0]+step]-p_sharp_cumsum[t_u[0]])
                         * p[t_u[0]+step-1]) < 0,
                     jnp.sum(
                         (p_sharp_cumsum[t_u[0]+step]-p_sharp_cumsum[t_u[0]])
                         * p[t_u[0]]) < 0)),
            (T//2, False))

        return uturn

    @partial(jit, static_argnums=(0, ))
    def _check_stopping(self, q, p, log_pr, aux, log_u):
        """
        Check the stopping condition. New elements are assumed to be in the
        positive direction.

        Arguments
        ---------
        q : array
        velocity : array
        log_pr : array
        aux : dict
        log_u : float or tuple

        Returns
        -------
        stop : boolean
            True if a stopping condition is met.
        discard : boolean
            True if the new additions are to be discarded.
        divergent : boolean
            True if energy preservation failed by self.delta_max.
        """
        T = q.shape[0]

        # Divergent transition
        if self.energy_check == 'min-max':
            stop, discard, divergent, found = jax.lax.cond(
                jnp.logical_or(
                    jnp.max(log_pr[T//2:]) - jnp.min(log_pr[T//2:])
                    > self.delta_max,
                    jnp.any(~jnp.isfinite(log_pr))),
                lambda _: (True, True, True, True),
                lambda _: (False, False, False, False),
                operand=None)
            stop, discard, divergent, found = jax.lax.cond(
                ~found,
                lambda _: jax.lax.cond(
                    jnp.max(log_pr) - jnp.min(log_pr) > self.delta_max,
                    lambda _: (True, False, True, True),
                    lambda _: (False, False, False, False),
                    operand=None),
                lambda _: (stop, discard, divergent, found),
                operand=None)
        else:
            stop, discard, divergent, found = jax.lax.cond(
                jnp.logical_or(
                    jnp.any(log_pr - log_u < -self.delta_max),
                    jnp.any(~jnp.isfinite(log_pr))),
                lambda _: (True, True, True, True),
                lambda _: (False, False, False, False),
                operand=None)

        # Compute p_sharp
        p_sharp = jax.lax.cond(
            ~found,
            lambda _: self._compute_p_sharp(q, p, aux),
            lambda _: jnp.zeros(p.shape),
            operand=None)
        p_sharp_cumsum = jnp.concatenate(
            [jnp.zeros((1, p.shape[1])), jnp.cumsum(p_sharp, axis=0)], axis=0)

        uturn_dims = np.concatenate(
            [self.mass_blocks[b_id] for b_id in self.uturn_blocks])
        pu = p[:, uturn_dims]
        p_sharp_cumsum = p_sharp_cumsum[:, uturn_dims]

        # U-turn within subtrees
        stop, discard, divergent, found = jax.lax.cond(
            ~found,
            lambda _: jax.lax.cond(
                jax.lax.while_loop(  # l_u = (level, uturn)
                    lambda l_u: jnp.logical_and(2**l_u[0] < T, ~l_u[1]),
                    lambda l_u: (l_u[0]+1, self._check_uturn(pu, p_sharp_cumsum, l_u[0])),
                    (1, False))[1],
                lambda _: (True, True, False, True),
                lambda _: (False, False, False, False),
                operand=None),
            lambda _: (stop, discard, divergent, found),
            operand=None)

        # U-turn in full tree
        stop, discard, divergent, found = jax.lax.cond(
            ~found,
            lambda _: jax.lax.cond(
                jnp.logical_or(
                    jnp.dot(p_sharp_cumsum[-1], pu[-1]) < 0,
                    jnp.dot(p_sharp_cumsum[-1], pu[0]) < 0),
                lambda _: (True, False, False, True),
                lambda _: (False, False, False, False),
                operand=None),
            lambda _: (stop, discard, divergent, found),
            operand=None)

        # Reached max_depth
        stop, discard, divergent, found = jax.lax.cond(
            ~found,
            lambda _: jax.lax.cond(
                T >= 2**self.max_depth,
                lambda _: (True, False, False, True),
                lambda _: (False, False, False, False),
                operand=None),
            lambda _: (stop, discard, divergent, found),
            operand=None)

        return stop, discard, divergent
