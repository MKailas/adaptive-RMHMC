""" hmc.py

Hamiltonian Monte Carlo and variants.
"""

from functools import partial
import logging


import numpy as np
import jax.numpy as jnp
from jax import jit, grad, vmap
from jax import random
import jax.lax
from jax.scipy.linalg import solve_triangular


from .sampler import Chain
from .cholesky import chol_update


class BaseHMC(Chain):
    """
    Base class for HMC samplers.

    Arguments
    ---------
    step : float
        Step size. (Initial, if combined with step size adaptation.)
    mass_blocks : list
        List of integer arrays for indexing blocks of coordinates.
    mass_inv : list
        List of inverse mass matrices corresponding to mass_blocks.
    full_statistics : bool
        Saves more statistics when True.
    """
    def __init__(self,
                 step,
                 *args,
                 mass_blocks=None,
                 mass_inv=None,
                 full_statistics=False,
                 **kwargs):
        super().__init__(*args, **kwargs)

        self._precompute_aux.extend(["u", "xi"])

        if mass_blocks is None:
            self.mass_blocks = [np.arange(self.dimension)]
        else:
            self.mass_blocks = mass_blocks

        if mass_inv is None:
            self.mass_inv = [np.array(1.) for dims in self.mass_blocks]
        else:
            self.mass_inv = mass_inv
            assert len(self.mass_inv) == len(self.mass_blocks)

        self._integrator = [self._step_lin for dims in self.mass_blocks]

        self.initial_step = step

        self.full_statistics = full_statistics

    def sample(self, *args, **kwargs):
        self._precompute()

        return super().sample(*args, **kwargs)

    def _precompute(self):
        self.d_logpdf = jit(grad(self.logpdf))
        self.mass_inv_chol = \
            [np.sqrt(mi) if len(mi.shape) < 2 else np.linalg.cholesky(mi)
             for mi in self.mass_inv]

    def _initialize_auxiliaries(self, N, burnin, key, initial_sample):
        auxiliary_variables = {
            "momentum": np.zeros(self.dimension),
            "step": np.asarray(self.initial_step),
            "H": np.zeros(1)}

        try:
            auxiliary_variables["grad"] = self.d_logpdf(initial_sample)
        except TypeError:
            auxiliary_variables["grad"] = self.d_logpdf(
                initial_sample[0], *initial_sample[1])

        subkeys = random.split(key)
        auxiliary_variables["u"] = np.asarray(random.uniform(
            subkeys[0], shape=(burnin+N, )))
        auxiliary_variables["xi"] = np.asarray(random.normal(
            subkeys[1], shape=(burnin+N, self.dimension)))

        return auxiliary_variables

    @partial(jit, static_argnums=(0, 2))
    def _mass_mul(self, v, b_id, aux):
        try:
            m = aux["mass_"+str(b_id)]

            if len(m.shape) < 2:
                mv = m * v
            else:
                mv = jnp.matmul(m, v)

            return mv
        except KeyError:
            pass

        try:
            m_chol = aux["mass_chol_"+str(b_id)]

            if len(m_chol.shape) < 2:
                mv = jnp.square(m_chol) * v
            else:
                mv = jnp.matmul(m_chol, jnp.matmul(m_chol.T, v))

            return mv
        except KeyError:
            pass

        try:
            mi = aux["mass_inv_"+str(b_id)]

            if len(mi.shape) < 2:
                mv = v / mi

                return mv
        except KeyError:
            pass

        try:
            mi_chol = aux["mass_inv_chol_"+str(b_id)]
        except KeyError:
            mi_chol = self.mass_inv_chol[b_id]

        if len(mi.shape) < 2:
            mv = v / jnp.square(mi_chol)
        else:
            lv = solve_triangular(mi_chol, v, lower=True)
            mv = solve_triangular(mi_chol.T, lv, lower=False)

        return mv

    @partial(jit, static_argnums=(0, 2))
    def _mass_chol_mul(self, v, b_id, aux):
        try:
            m_chol = aux["mass_chol_"+str(b_id)]

            if len(m_chol.shape) < 2:
                lv = m_chol * v
            else:
                lv = jnp.matmul(m_chol, v)

            return lv
        except KeyError:
            pass

        try:
            mi_chol = aux["mass_inv_chol_"+str(b_id)]
        except KeyError:
            mi_chol = self.mass_inv_chol[b_id]

        if len(mi_chol.shape) < 2:
            lv = v / mi_chol
        else:
            lv = solve_triangular(mi_chol.T, v, lower=False)

        return lv

    @partial(jit, static_argnums=(0, 2))
    def _mass_inv_mul(self, v, b_id, aux):
        try:
            m = aux["mass_"+str(b_id)]

            if len(m.shape) < 2:
                miv = v / m

                return miv
        except KeyError:
            pass

        try:
            m_chol = aux["mass_chol_"+str(b_id)]

            if len(m_chol.shape) < 2:
                miv = v / jnp.square(m_chol)
            else:
                liv = solve_triangular(m_chol, v, lower=True)
                miv = solve_triangular(m_chol.T, liv, lower=False)

            return miv
        except KeyError:
            pass

        try:
            mi = aux["mass_inv_"+str(b_id)]

            if len(mi.shape) < 2:
                miv = mi * v
            else:
                miv = jnp.matmul(mi, v)

            return miv
        except KeyError:
            pass

        try:
            mi_chol = aux["mass_inv_chol_"+str(b_id)]
        except KeyError:
            mi_chol = self.mass_inv_chol[b_id]

        if len(mi_chol.shape) < 2:
            miv = jnp.square(mi_chol) * v
        else:
            ltv = jnp.matmul(mi_chol.T, v)
            miv = jnp.matmul(mi_chol, ltv)

        return miv

    @partial(jit, static_argnums=(0, 2))
    def _mass_inv_cholT_mul(self, v, b_id, aux):
        try:
            m_chol = aux["mass_chol_"+str(b_id)]

            if len(m_chol.shape) < 2:
                micv = v / m_chol
            else:
                micv = solve_triangular(m_chol, v, lower=True)

            return micv
        except KeyError:
            pass

        try:
            mi_chol = aux["mass_inv_chol_"+str(b_id)]
        except KeyError:
            mi_chol = self.mass_inv_chol[b_id]

        if len(mi_chol.shape) < 2:
            micv = mi_chol * v
        else:
            micv = jnp.matmul(mi_chol.T, v)

        return micv

    @partial(jit, static_argnums=(0, 3))
    def _step_lin(self, q, p, b_id, aux):
        step = aux["step"]

        qq = q + step * self._mass_inv_mul(p, b_id, aux)

        return qq, p

    @partial(jit, static_argnums=(0, ))
    def _step(self, q, p, g, aux):
        step = aux["step"]

        pp = p + 0.5 * step * g
        q_new, p_new = [], []
        for b_id, dims in enumerate(self.mass_blocks):
            qn, pn = self._integrator[b_id](q[dims], pp[dims], b_id, aux)
            q_new.append(qn)
            p_new.append(pn)

        qq = jnp.zeros(self.dimension)
        for b_id, dims in enumerate(self.mass_blocks):
            qq = qq.at[dims].set(q_new[b_id])
            pp = pp.at[dims].set(p_new[b_id])

        try:
            gg = self.d_logpdf(qq)
        except TypeError:
            gg = self.d_logpdf(qq, *aux["logpdf_args"])
        pp = pp + 0.5 * step * gg

        return qq, pp, gg

    @partial(jit, static_argnums=(0, ))
    def _accept(self, x1, x2, aux):
        threshold = self.aug_logpdf(*x2, aux) - self.aug_logpdf(*x1, aux)

        u = 1. - aux["u"]
        return jax.lax.cond(
            jnp.log(u) < threshold,
            lambda _: (True, threshold),
            lambda _: (False, threshold),
            operand=None)

    @partial(jit, static_argnums=(0, ))
    def aug_logpdf(self, q, p, aux):
        try:
            q_logpdf = self.logpdf(q)
        except TypeError:
            q_logpdf = self.logpdf(q, *aux["logpdf_args"])

        p_logpdf = sum(
            [-0.5*jnp.sum(
                jnp.square(self._mass_inv_cholT_mul(p[dims], b_id, aux)))
             for b_id, dims in enumerate(self.mass_blocks)])

        return q_logpdf + p_logpdf

    @partial(jit, static_argnums=(0, ))
    def _get_sample(self, q, aux):
        p = jnp.zeros(q.shape)
        for b_id, dims in enumerate(self.mass_blocks):
            xi = aux["xi"][dims]
            p = p.at[dims].set(self._mass_chol_mul(xi, b_id, aux))

        smp, aux, stat = self._integrate(q, p, aux)

        return smp, aux, stat


class HMC(BaseHMC):
    """
    Hamiltonian Monte Carlo.

    Arguments
    ---------
    T : int
        Number of steps.
    step : float
    dimension : int
    full_statistics : bool
        Saves integration paths when True.
    """
    def __init__(self, T, *args, **kwargs):
        self.T = int(T)

        super().__init__(*args, **kwargs)

    @partial(jit, static_argnums=(0, ))
    def _integrate(self, q0, p0, aux):
        step_partial = partial(self._step, aux=aux)

        q, p, g = jax.lax.fori_loop(
            0, self.T,
            lambda i, qpg: step_partial(qpg[0], qpg[1], qpg[2]),
            (q0, p0, aux["grad"]))

        accept, logH = self._accept((q0, p0), (q, p), aux)
        smp, p_new, g_new = jax.lax.cond(
            accept,
            lambda _: (q, p, g),
            lambda _: (q0, p0, aux["grad"]),
            operand=None)

        H = jnp.minimum(jnp.exp(logH), 1)
        aux["momentum"] = p_new
        aux["grad"] = g_new
        aux["H"] = H
        stat = {"n_grad": self.T, "accept": accept}
        if self.full_statistics:
            stat = {**stat, "proposal": (q, p)}

        return smp, aux, stat


class PMRHMC(BaseHMC):
    """
    1-step Hamiltonian Monte Carlo with partial momentum refresh.

    Arguments
    ---------
    step : float
    dimension : int
    noise : float
        Strength of noise.
    full_statistics : bool
        Saves integration paths when True.
    """
    def __init__(self, *args, noise=1., **kwargs):
        self.noise = noise

        super().__init__(*args, **kwargs)

    @partial(jit, static_argnums=(0, ))
    def _get_sample(self, q, aux):
        # Partial momentum refresh
        p = aux["momentum"]

        xi = jnp.concatenate(
            [self._mass_chol_mul(aux["xi"][dims], b_id, aux)
             for b_id, dims
             in enumerate(self.mass_blocks)])

        p = jnp.exp(-self.noise * aux["step"]) * p \
            + jnp.sqrt(1 - jnp.exp(-2*self.noise*aux["step"])) * xi

        smp, aux, stat = self._integrate(q, p, aux)

        return smp, aux, stat

    @partial(jit, static_argnums=(0, ))
    def _integrate(self, q0, p0, aux):
        q, p, g = self._step(q0, p0, aux["grad"], aux)

        accept, logH = self._accept((q0, p0), (q, p), aux)
        smp, p_new, g_new = jax.lax.cond(
            accept,
            lambda _: (q, p, g),
            lambda _: (q0, -p0, aux["grad"]),
            operand=None)

        H = jnp.minimum(jnp.exp(logH), 1)
        aux["momentum"] = p_new
        aux["grad"] = g_new
        aux["H"] = H
        stat = {"n_grad": 1, "accept": accept}
        if self.full_statistics:
            stat["proposal"] = (q, p)

        return smp, aux, stat


class NUTS(BaseHMC):
    """
    No-U-Turn Sampler.

    Arguments
    ---------
    h : float
        Step size.
    dimension : int
    full_statistics : bool
        Saves integration paths when True.
    sampling : str
        One of 'slice', 'multinomial', 'forced-move', 'tree-biased'. How to
        draw sample from tree-indexed integration path.
    energy_check : str
        One of 'initial', 'min-max'.
    delta_max : float
        Stopping bound for log-pdf.
    max_depth : int
        Maximum tree depth.
    """
    def __init__(self, *args,
                 sampling='tree-biased', energy_check='initial',
                 uturn_blocks=None,
                 delta_max=1000., max_depth=10,
                 **kwargs):
        self.sampling = sampling
        self.energy_check = energy_check
        self.delta_max = delta_max
        self.max_depth = max_depth

        super().__init__(*args, **kwargs)

        if uturn_blocks is None:
            self.uturn_blocks = np.arange(len(self.mass_blocks))
        else:
            self.uturn_blocks = np.array(uturn_blocks)

        self._precompute_aux.extend(["u2", "v"])

    @partial(jit, static_argnums=(0, ))
    def _step_acc_inner(self, carry, _):
        q, p, g, aux = carry

        qq, pp, gg = self._step(q, p, g, aux)
        lp = self.aug_logpdf(qq, pp, aux)

        return (qq, pp, gg, aux), (qq, pp, gg, lp)

    @partial(jit, static_argnums=(0, 5))
    def _step_acc(self, q, p, g, aux, T):
        _, (q_new, p_new, g_new, log_pr_new) = jax.lax.scan(
            self._step_acc_inner,
            (q, p, g, aux),
            None,
            length=T)

        return q_new, p_new, g_new, log_pr_new

    @partial(jit, static_argnums=(0, ))
    def _check_uturn(self, q, p, level):
        T = q.shape[0]
        step = 2**level

        t, uturn = jax.lax.while_loop(
            lambda t_u: jnp.logical_and(t_u[0] < T, ~t_u[1]),
            lambda t_u:
                (t_u[0] + step,
                 jnp.logical_or(
                     jnp.sum(
                         (q[t_u[0]+step-1]-q[t_u[0]]) * p[t_u[0]+step-1]) < 0,
                     jnp.sum(
                         (q[t_u[0]+step-1]-q[t_u[0]]) * p[t_u[0]]) < 0)),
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

        uturn_dims = np.concatenate(
            [self.mass_blocks[b_id] for b_id in self.uturn_blocks])
        qu, pu = q[:, uturn_dims], p[:, uturn_dims]

        # U-turn within subtrees
        stop, discard, divergent, found = jax.lax.cond(
            ~found,
            lambda _: jax.lax.cond(
                jax.lax.while_loop(  # l_u = (level, uturn)
                    lambda l_u: jnp.logical_and(2**l_u[0] < T, ~l_u[1]),
                    lambda l_u: (l_u[0]+1, self._check_uturn(qu, pu, l_u[0])),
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
                    jnp.dot(qu[-1]-qu[0], pu[-1]) < 0,
                    jnp.dot(qu[-1]-qu[0], pu[0]) < 0),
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

    def _tree_biased_sample(self, log_pr, v, u):
        if len(v) < 1:
            return 0

        max_log_pr = np.max(log_pr)
        pr_u = np.exp(log_pr - max_log_pr)
        pr = pr_u / np.sum(pr_u)

        offset = 0
        for vv, step in zip(v[::-1], 2**np.arange(len(v))[::-1]):
            w_l = np.sum(pr[offset:offset+step])
            w_r = np.sum(pr[offset+step:offset+2*step])

            if vv:
                if w_l > 0:
                    mult = (np.maximum(0., 1.-w_r/w_l),
                            np.minimum(1., w_r/w_l))
                else:
                    mult = (0., 1.)
            else:
                if w_r > 0:
                    mult = (np.minimum(1., w_l/w_r),
                            np.maximum(0., 1.-w_l/w_r))
                else:
                    mult = (1., 0.)

            pr_u_l = pr[offset:offset+step] * mult[0]
            pr_u_r = pr[offset+step:offset+2*step] * mult[1]
            w_l_new = np.sum(pr_u_l)
            w_r_new = np.sum(pr_u_r)
            if w_l_new + w_r_new > 0:
                reweight = (w_l+w_r) / (w_l_new + w_r_new)
                pr[offset:offset+step] = pr_u_l * reweight
                pr[offset+step:offset+2*step] = pr_u_r * reweight

            offset += 0 if vv else step

            if (vv and w_l == 0) or (not vv and w_r == 0):
                break

        acc_ind = np.searchsorted(np.cumsum(pr), u)

        return acc_ind

    def _integrate(self, q0, p0, aux):
        q = np.zeros((2, self.dimension))
        p = np.zeros((2, self.dimension))
        g = np.zeros((2, self.dimension))
        log_pr = np.zeros(2)

        q[0], p[0], g[0] = q0, p0, aux["grad"]
        log_pr[0] = log_pr_0 = self.aug_logpdf(q[0], p[0], aux)
        if self.sampling == 'slice':
            log_u = np.log(1.-aux["u"]) + log_pr_0
        else:
            log_u = log_pr_0

        # Build tree-indexed integration path
        v = aux["v"]
        depth = 0
        q[1], p[1], g[1] = self._step(q[0], p[0], g[0], aux)
        log_pr[1] = self.aug_logpdf(q[1], p[1], aux)
        n_grad = 1

        stop, discard, divergent = self._check_stopping(
            q, p, log_pr, aux, log_u)
        if discard:
            H = 0.
            q, p, g, log_pr = q[:1], p[:1], g[:1], log_pr[:1]
        elif stop:
            H = np.minimum(1., np.exp(log_pr[1]-log_pr_0))
        while not stop:
            depth += 1

            if not v[depth]:
                q, p, g, log_pr = \
                    q[::-1], -p[::-1], g[::-1], log_pr[::-1]

            q_new, p_new, g_new, log_pr_new = self._step_acc(
                q[-1], p[-1], g[-1], aux, q.shape[0])
            q = np.concatenate([q, q_new], axis=0)
            p = np.concatenate([p, p_new], axis=0)
            g = np.concatenate([g, g_new], axis=0)
            log_pr = np.concatenate([log_pr, log_pr_new])

            stop, discard, divergent = self._check_stopping(
                q, p, log_pr, aux, log_u)
            n_grad = len(q)-1
            if discard:
                T = len(q)//2
                H = (np.sum(np.minimum(1., np.exp(log_pr-log_pr_0))) - 1) \
                    / (2*T - 1)
                q, p, g, log_pr = q[:T], p[:T], g[:T], log_pr[:T]
            elif stop:
                T = len(q)
                H = (np.sum(np.minimum(1., np.exp(log_pr-log_pr_0))) - 1) \
                    / (T - 1)

            if not v[depth]:
                q, p, g, log_pr = \
                    q[::-1], -p[::-1], g[::-1], log_pr[::-1]

        v = v[:depth+1] if (not discard) or depth < 1 else v[:depth]

        # Sample from tree-indexed integration path
        if self.sampling == 'slice':
            accept = np.array(log_pr > log_u)
            n_accept = np.count_nonzero(accept)
            if n_accept < 2:
                smp, aux["momentum"] = q0, p0
            else:
                acc_ind = np.arange(len(q))[accept][int(n_accept * aux["u2"])]
                smp, aux["momentum"], aux["grad"] = \
                    q[acc_ind], p[acc_ind], g[acc_ind]
        elif self.sampling == 'multinomial' or self.sampling == 'forced-move':
            max_log_pr = np.max(log_pr)
            sum_pr = np.sum(np.exp(log_pr-max_log_pr))
            pr = np.exp(log_pr-max_log_pr) / sum_pr

            if self.sampling == 'forced-move' and depth > 0:
                init_ind = \
                    np.sum(2**np.arange(v.shape[0]) * np.where(v, 0, 1))
                denominator = 1 - np.minimum(pr, pr[init_ind])
                if np.all(denominator) > 0:
                    pr = pr / denominator
                    pr[init_ind] = \
                        np.maximum(1 - np.sum(pr) + pr[init_ind], 0.)

            acc_ind = np.searchsorted(np.cumsum(pr), aux["u2"])
            smp, aux["momentum"], aux["grad"] = \
                q[acc_ind], p[acc_ind], g[acc_ind]
        elif self.sampling == 'tree-biased':
            if discard and depth < 1:
                acc_ind = 0
            else:
                acc_ind = self._tree_biased_sample(log_pr, v, aux["u2"])

            smp, aux["momentum"], aux["grad"] = \
                q[acc_ind], p[acc_ind], g[acc_ind]

        # Step size adaptation target
        if depth > 0 or not discard:
            if v[-1]:
                H = np.mean(
                    np.exp(np.minimum(log_pr[len(q)//2:] - log_pr_0, 0)))
            else:
                H = np.mean(
                    np.exp(np.minimum(log_pr[:len(q)//2] - log_pr_0, 0)))
        else:
            H = 0.

        # Return
        aux["H"] = H
        stat = {"n_grad": n_grad,
                "log_u": log_u,
                "v": v,
                "divergent": divergent}
        if self.full_statistics:
            stat["path"] = (q, p)
            stat["accept"] = \
                not (np.all(smp == q0) and np.all(aux["momentum"] == p0))

        return smp, aux, stat

    def _get_sample(self, q, aux):
        p = jnp.zeros(q.shape)
        for b_id, dims in enumerate(self.mass_blocks):
            xi = aux["xi"][dims]
            p = p.at[dims].set(self._mass_chol_mul(xi, b_id, aux))

        smp, aux, stat = self._integrate(q, p, aux)

        return smp, aux, stat

    def _initialize_auxiliaries(self, N, burnin, key, initial_sample):
        key, *subkeys = random.split(key, 3)

        auxiliary_variables = \
            super()._initialize_auxiliaries(N, burnin, key, initial_sample)

        auxiliary_variables["u2"] = np.asarray(random.uniform(
            subkeys[0], shape=(burnin+N, )))

        auxiliary_variables["v"] = np.concatenate(
            [np.full((burnin+N, 1), True),
             np.asarray(random.bernoulli(
                 subkeys[1], shape=(burnin+N, self.max_depth-1)))],
            axis=1)

        return auxiliary_variables


class NDAAdaptationMixin(BaseHMC):
    """
    Nesterov's dual averaging adaptation for step size.

    Arguments
    ---------
    alpha_0 : float
        Target acceptance.
    kappa_step : float
        Decay exponent of adaptation schedule.
    gamma, t_0 : floats
        Adaptation parameters.
    """
    def __init__(self, *args,
                 alpha_0=0.8, gamma=0.05, kappa_step=0.75, t_0=10,
                 **kwargs):
        super().__init__(*args, **kwargs)

        self.alpha_0 = alpha_0
        self.gamma, self.kappa_step, self.t_0 = gamma, kappa_step, t_0

    def _initialize_auxiliaries(self, N, burnin, key, initial_sample):
        auxiliary_variables = super()._initialize_auxiliaries(
            N, burnin, key, initial_sample)

        auxiliary_variables["H_acc"] = np.zeros(1)

        return auxiliary_variables

    @partial(jit, static_argnums=(0, ))
    def _adapt(self, n, smp, aux, stat):
        smp, aux, stat = super()._adapt(n, smp, aux, stat)

        mu = np.log(10*self.initial_step)

        aux["H"] = jax.lax.cond(
            jnp.isfinite(aux["H"]),
            lambda _: aux["H"],
            lambda _: 0.,
            operand=None)
        aux["H_acc"] = aux["H_acc"] + aux["H"]

        x_new = mu \
            - jnp.sqrt(n) / self.gamma / (n + self.t_0) * (n*self.alpha_0 - aux["H_acc"])
        eta = jnp.power(n, -self.kappa_step)
        aux["step"] = jnp.exp(eta*x_new + (1-eta)*jnp.log(aux["step"]))

        return smp, aux, stat


class RMAdaptationMixin(BaseHMC):
    """
    Robbins--Monro adaptation of step size.

    Arguments
    ---------
    alpha_0 : float
        Target acceptance.
    kappa_step : float
        Decay exponent of adaptation schedule.
    """
    def __init__(self, *args,
                 alpha_0=0.8, kappa_step=0.75, alpha_step=1.,
                 n_0_step=5, polyak_step=True,
                 **kwargs):
        super().__init__(*args, **kwargs)

        self.alpha_0 = alpha_0
        self.kappa_step, self.alpha_step = kappa_step, alpha_step

        self.n_0_step, self.polyak_step = n_0_step, polyak_step

    @partial(jit, static_argnums=(0, ))
    def _adapt(self, n, smp, aux, stat):
        smp, aux, stat = super()._adapt(n, smp, aux, stat)

        aux["H"] = jax.lax.cond(
            jnp.isfinite(aux["H"]),
            lambda _: aux["H"],
            lambda _: 0.,
            operand=None)

        eta_0 = self.alpha_step \
            * jnp.power(self.n_0_step + n, -self.kappa_step)
        eta_1 = self.alpha_step \
            * jnp.power(self.n_0_step + n, -self.kappa_step) \
            / np.sqrt(self.alpha_0 * (1-self.alpha_0))

        dx = self.alpha_0 - aux["H"]

        if self.polyak_step:
            aux["x_est_step"] = aux["x_est_step"] - eta_1*dx
            aux["step"] = jnp.exp(
                (1-eta_0)*jnp.log(aux["step"]) + eta_0*aux["x_est_step"])
        else:
            aux["step"] = jnp.exp(jnp.log(aux["step"]) - eta_1*dx)

        return smp, aux, stat

    def _initialize_auxiliaries(self, N, burnin, key, initial_sample):
        auxiliary_variables = \
            super()._initialize_auxiliaries(N, burnin, key, initial_sample)

        if self.polyak_step:
            auxiliary_variables["x_est_step"] = \
                np.asarray(np.log(self.initial_step))

        return auxiliary_variables


class AdaptiveRMAdaptationMixin(BaseHMC):
    """
    Accelerated Robbins--Monro adaptation of step size.

    Arguments
    ---------
    alpha_0 : float
        Target acceptance.
    kappa_step : float
        Decay exponent of adaptation schedule.
    """
    def __init__(self, *args,
                 alpha_0=0.8, kappa_step=0.75, alpha_step=1.,
                 n_0_step=5, polyak_step=True,
                 **kwargs):
        super().__init__(*args, **kwargs)

        self.alpha_0 = alpha_0
        self.kappa_step, self.alpha_step = kappa_step, alpha_step

        self.n_0_step, self.polyak_step = n_0_step, polyak_step

    @partial(jit, static_argnums=(0, ))
    def _adapt(self, n, smp, aux, stat):
        smp, aux, stat = super()._adapt(n, smp, aux, stat)

        aux["H"] = jax.lax.cond(
            jnp.isfinite(aux["H"]),
            lambda _: aux["H"],
            lambda _: 0.,
            operand=None)

        eta_0 = self.alpha_step \
            * jnp.power(self.n_0_step + n, -self.kappa_step)
        eta_1 = self.alpha_step \
            * jnp.power(self.n_0_step + aux["n_eff_step"], -self.kappa_step) \
            / np.sqrt(self.alpha_0 * (1-self.alpha_0))
        dx = self.alpha_0 - aux["H"]

        if self.polyak_step:
            aux["x_est_step"] = aux["x_est_step"] - eta_1*dx
            aux["step"] = jnp.exp(
                (1-eta_0)*jnp.log(aux["step"]) + eta_0*aux["x_est_step"])
        else:
            aux["step"] = jnp.exp(jnp.log(aux["step"]) - eta_1*dx)

        sign = jnp.sign(dx)
        aux["n_eff_step"] = aux["n_eff_step"] \
            + jnp.where(sign*aux["prev_sign"] < 0, 1, 0)
        aux["prev_sign"] = sign

        return smp, aux, stat

    def _initialize_auxiliaries(self, N, burnin, key, initial_sample):
        auxiliary_variables = \
            super()._initialize_auxiliaries(N, burnin, key, initial_sample)

        if self.polyak_step:
            auxiliary_variables["x_est_step"] = \
                np.asarray(np.log(self.initial_step))
        auxiliary_variables["n_eff_step"] = np.ones(1)
        auxiliary_variables["prev_sign"] = np.ones(1)

        return auxiliary_variables


class MassAdaptationMixin(BaseHMC):
    """
    Base class for mass matrix adaptation.

    Arguments
    ---------
    kappa_mass : list
        Decay exponent of adaptation schedule for each coordinate block.
    max_eta : list
        Maximum adaptation rate for each coordinate block.
    polyak : list
        Whether to use Polyak averaging in each coordinate block.
    """
    def __init__(self, *args,
                 alpha_mass=None, kappa_mass=None,
                 n_0=None, polyak=None,
                 mass_adapt_method="chisq",
                 **kwargs):
        super().__init__(*args, **kwargs)

        self.mass_adapt_blocks = [None for dims in self.mass_blocks]
        self.mass_adapt_method = mass_adapt_method

        if alpha_mass is None:
            self.alpha_mass = [1. for dims in self.mass_blocks]
        else:
            self.alpha_mass = alpha_mass
            assert len(self.alpha_mass) == len(self.mass_blocks)

        if kappa_mass is None:
            self.kappa_mass = [0.75 for dims in self.mass_blocks]
        else:
            self.kappa_mass = kappa_mass
            assert len(self.kappa_mass) == len(self.mass_blocks)

        if n_0 is None:
            self.n_0 = [5 for dims in self.mass_blocks]
        else:
            self.n_0 = n_0
            assert len(self.max_eta) == len(self.mass_blocks)

        if polyak is None:
            self.polyak = [False for dims in self.mass_blocks]
        else:
            self.polyak = polyak
            assert len(self.polyak) == len(self.mass_blocks)

    @partial(jit, static_argnums=(0, 1))
    def _get_block_mean(self, b_id, aux):
        if self.mass_adapt_blocks[b_id] is not None:
            return aux["block_mean_"+str(b_id)]
        else:
            return super()._get_block_mean(b_id, aux)

    def _initialize_auxiliaries(self, N, burnin, key, initial_sample):
        auxiliary_variables = super()._initialize_auxiliaries(
            N, burnin, key, initial_sample)

        for b_id in [bb
                     for bb, mab in enumerate(self.mass_adapt_blocks)
                     if mab is not None]:
            auxiliary_variables["mass_inv_chol_"+str(b_id)] = \
                self.mass_inv_chol[b_id]
            try:
                auxiliary_variables["block_mean_"+str(b_id)] = \
                    initial_sample[self.mass_blocks[b_id]]
            except TypeError:
                auxiliary_variables["block_mean_"+str(b_id)] = \
                    initial_sample[0][self.mass_blocks[b_id]]

            if self.polyak[b_id]:
                auxiliary_variables["mass_inv_est_chol_"+str(b_id)] = \
                    self.mass_inv_chol[b_id]

        return auxiliary_variables


class FullRankMassAdaptationMixin(MassAdaptationMixin):
    """
    Full-rank adaptation of mass matrix by empirical covariance matrix.
    """
    def __init__(self, *args,
                 full_mass_adapt_blocks=None,
                 **kwargs):
        super().__init__(*args, **kwargs)

        assert len(full_mass_adapt_blocks) == len(self.mass_blocks)

        for b_id, fmab in enumerate(full_mass_adapt_blocks):
            if fmab:
                self.mass_adapt_blocks[b_id] = "full"

                if len(self.mass_inv[b_id].shape) < 2:
                    self.mass_inv[b_id] = np.eye(len(self.mass_blocks[b_id]))
                    logging.warning(
                        "Setting unit inverse mass in block {}".format(b_id))

    @partial(jit, static_argnums=(0, ))
    def _adapt(self, n, smp, aux, stat):
        smp, aux, stat = super()._adapt(n, smp, aux, stat)

        for b_id in [bb
                     for bb, mab
                     in enumerate(self.mass_adapt_blocks) if mab == "full"]:
            eta = self.alpha_mass[b_id] \
                * jnp.power(self.n_0[b_id]+n, -self.kappa_mass[b_id])

            ss = smp[self.mass_blocks[b_id]]
            mu = aux["block_mean_"+str(b_id)]

            if self.polyak[b_id]:
                mie_chol = aux["mass_inv_est_chol_"+str(b_id)]
                aux["mass_inv_est_chol_"+str(b_id)] = chol_update(
                    jnp.sqrt(1-eta) * mie_chol, jnp.sqrt(eta) * (ss-mu))
                aux["mass_inv_chol_"+str(b_id)] = \
                    (1-eta)*aux["mass_inv_chol_"+str(b_id)] \
                    + eta*aux["mass_inv_est_chol_"+str(b_id)]
            else:
                mi_chol = aux["mass_inv_chol_"+str(b_id)]
                aux["mass_inv_chol_"+str(b_id)] = chol_update(
                    jnp.sqrt(1-eta) * mi_chol, jnp.sqrt(eta) * (ss-mu))

            aux["block_mean_"+str(b_id)] = (1-eta)*mu + eta*ss

        return smp, aux, stat


class DiagonalMassAdaptationMixin(MassAdaptationMixin):
    """
    Diagonal adaptation of mass matrix by empirical covariance matrix.
    """
    def __init__(self, *args,
                 diag_mass_adapt_blocks=None,
                 **kwargs):
        super().__init__(*args, **kwargs)

        assert len(diag_mass_adapt_blocks) == len(self.mass_blocks)

        for b_id, dmab in enumerate(diag_mass_adapt_blocks):
            if dmab:
                self.mass_adapt_blocks[b_id] = "diag"

                if len(self.mass_inv[b_id].shape) != 1:
                    self.mass_inv[b_id] = np.ones(len(self.mass_blocks[b_id]))
                    logging.warning(
                        "Setting unit inverse mass in block {}".format(b_id))

    @partial(jit, static_argnums=(0, ))
    def _adapt(self, n, smp, aux, stat):
        smp, aux, stat = super()._adapt(n, smp, aux, stat)

        for b_id in [bb
                     for bb, mab in enumerate(self.mass_adapt_blocks)
                     if mab == "diag"]:
            eta = self.alpha_mass[b_id] \
                * jnp.power(self.n_0[b_id]+n, -self.kappa_mass[b_id])

            ss = smp[self.mass_blocks[b_id]]
            mu = aux["block_mean_"+str(b_id)]

            if self.polyak[b_id]:
                mie_chol = aux["mass_inv_est_chol_"+str(b_id)]
                mi_est = (1-eta)*jnp.square(mie_chol) + eta * jnp.square(ss-mu)
                aux["mass_inv_est_chol_"+str(b_id)] = jnp.sqrt(mi_est)
                aux["mass_inv_chol_"+str(b_id)] = \
                    (1-eta)*aux["mass_inv_chol_"+str(b_id)] \
                    + eta*aux["mass_inv_est_chol_"+str(b_id)]
            else:
                aux["mass_inv_chol_"+str(b_id)] = jnp.sqrt(
                    (1-eta) * jnp.square(aux["mass_inv_chol_"+str(b_id)])
                    + eta * jnp.square(ss-mu))

            aux["block_mean_"+str(b_id)] = (1-eta)*mu + eta*ss

        return smp, aux, stat


class FullRankHessianAdaptationMixin(MassAdaptationMixin):
    """
    Full-rank adaptation of mean Hessian matrix.
    """
    def __init__(self, *args,
                 full_hessian_adapt_blocks=None,
                 grad_mean=None, grad_clip=None,
                 **kwargs):
        super().__init__(*args, **kwargs)

        assert len(full_hessian_adapt_blocks) == len(self.mass_blocks)

        for b_id, fpab in enumerate(full_hessian_adapt_blocks):
            if fpab:
                self.mass_adapt_blocks[b_id] = "full_hessian"

                if len(self.mass_inv[b_id].shape) < 2:
                    self.mass_inv[b_id] = np.eye(self.dimension)
                    logging.warning(
                        "Setting unit inverse mass in block {}".format(b_id))

        if grad_mean is None:
            self.grad_mean = [
                True if mab == "full_hessian" else False
                for mab in self.mass_adapt_blocks]
        else:
            self.grad_mean = grad_mean
            assert len(grad_mean) == len(self.mass_blocks)

        if grad_clip is None:
            self.grad_clip = [None for dims in self.mass_blocks]
        else:
            self.grad_clip = grad_clip
            assert len(self.grad_clip) == len(self.mass_blocks)

        self.mass = []
        for mi in self.mass_inv:
            self.mass.append(np.linalg.inv(mi))

    @partial(jit, static_argnums=(0, ))
    def _adapt(self, n, smp, aux, stat):
        smp, aux, stat = super()._adapt(n, smp, aux, stat)

        for b_id in [bb for bb, mab
                     in enumerate(self.mass_adapt_blocks)
                     if mab == "full_hessian"]:
            eta = self.alpha_mass[b_id] \
                * jnp.power(self.n_0[b_id]+n, -self.kappa_mass[b_id])

            g = aux["grad"][self.mass_blocks[b_id]]
            if self.grad_mean[b_id]:
                gg = g - aux["grad_mean_"+str(b_id)]
            else:
                gg = g

            if self.grad_clip[b_id] is not None:
                A = aux["A_"+str(b_id)]
                m_chol = aux["mass_chol_"+str(b_id)]
                lig = solve_triangular(m_chol, gg, lower=True)
                lign = jnp.linalg.norm(lig)
                clip = lign > A
                gg = jax.lax.cond(
                    clip,
                    lambda _: A*gg/lign,
                    lambda _: gg,
                    operand=None)
                dx = eta * (self.grad_clip[b_id] - jnp.where(clip, 1, 0))
                aux["A_"+str(b_id)] = jnp.exp(jnp.log(A) - dx)

                stat["lign_"+str(b_id)] = lign
                stat["clip_"+str(b_id)] = clip
                stat["A_"+str(b_id)] = A

            if self.polyak[b_id]:
                me_chol = aux["mass_est_chol_"+str(b_id)]
                aux["mass_est_chol_"+str(b_id)] = chol_update(
                    jnp.sqrt(1-eta) * me_chol, jnp.sqrt(eta) * gg)
                aux["mass_chol_"+str(b_id)] = \
                    (1-eta)*aux["mass_chol_"+str(b_id)] \
                    + eta*aux["mass_est_chol_"+str(b_id)]
            else:
                m_chol = aux["mass_chol_"+str(b_id)]
                aux["mass_chol_"+str(b_id)] = chol_update(
                    jnp.sqrt(1-eta) * m_chol, jnp.sqrt(eta) * gg)

            if self.grad_mean[b_id]:
                aux["grad_mean_"+str(b_id)] = \
                    (1-eta)*aux["grad_mean_"+str(b_id)] + eta*g

        return smp, aux, stat

    def _initialize_auxiliaries(self, N, burnin, key, initial_sample):
        auxiliary_variables = super()._initialize_auxiliaries(
            N, burnin, key, initial_sample)

        for b_id in [bb
                     for bb, mab in enumerate(self.mass_adapt_blocks)
                     if mab == "full_hessian"]:
            mi = self.mass_inv[b_id]
            m = np.linalg.inv(mi)
            m_chol = np.linalg.cholesky(m)

            auxiliary_variables = {
                **auxiliary_variables,
                "mass_chol_"+str(b_id): m_chol}

            if self.grad_mean[b_id]:
                auxiliary_variables["grad_mean_"+str(b_id)] = \
                    auxiliary_variables["grad"][self.mass_blocks[b_id]]
            if self.polyak[b_id]:
                auxiliary_variables["mass_est_chol_"+str(b_id)] = m_chol
            if self.grad_clip[b_id] is not None:
                auxiliary_variables["A_"+str(b_id)] = \
                    np.sqrt(self.dimension)

        return auxiliary_variables


class DiagonalHessianAdaptationMixin(MassAdaptationMixin):
    """
    Diagonal adaptation of mean Hessian matrix.
    """
    def __init__(self, *args,
                 diag_hessian_adapt_blocks=None,
                 grad_mean=None, grad_clip=None,
                 **kwargs):
        super().__init__(*args, **kwargs)

        assert len(diag_hessian_adapt_blocks) == len(self.mass_blocks)

        for b_id, dpab in enumerate(diag_hessian_adapt_blocks):
            if dpab:
                self.mass_adapt_blocks[b_id] = "diag_hessian"

                if len(self.mass_inv[b_id].shape) > 1:
                    self.mass_inv[b_id] = np.diag(self.mass_inv[b_id])
                    logging.warning(
                        "Setting unit inverse mass in block {}".format(b_id))
                elif len(self.mass_inv[b_id].shape) < 1:
                    self.mass_inv[b_id] = \
                        np.full(len(self.mass_blocks[b_id]),
                                self.mass_inv[b_id])

        if grad_mean is None:
            self.grad_mean = [
                True if mab == "diag_hessian" else False
                for mab in self.mass_adapt_blocks]
        else:
            self.grad_mean = grad_mean
            assert len(grad_mean) == len(self.mass_blocks)

        if grad_clip is None:
            self.grad_clip = [None for dims in self.mass_blocks]
        else:
            self.grad_clip = grad_clip
            assert len(self.grad_clip) == len(self.mass_blocks)

        self.mass = []
        for mi in self.mass_inv:
            if len(mi.shape) > 1:
                self.mass.append(np.linalg.inv(mi))
            else:
                self.mass.append(1/mi)

    @partial(jit, static_argnums=(0, ))
    def _adapt(self, n, smp, aux, stat):
        smp, aux, stat = super()._adapt(n, smp, aux, stat)

        for b_id in [bb for bb, mab
                     in enumerate(self.mass_adapt_blocks)
                     if mab == "diag_hessian"]:
            eta = self.alpha_mass[b_id] \
                * jnp.power(self.n_0[b_id]+n, -self.kappa_mass[b_id])

            g = aux["grad"][self.mass_blocks[b_id]]
            if self.grad_mean[b_id]:
                gg = g - aux["grad_mean_"+str(b_id)]
            else:
                gg = g

            if self.grad_clip[b_id] is not None:
                if self.polyak[b_id]:
                    m_chol = aux["mass_est_chol_"+str(b_id)]
                else:
                    m_chol = aux["mass_chol_"+str(b_id)]

                A = aux["A_"+str(b_id)]
                lig = gg / m_chol
                clip = jnp.abs(lig) > A
                gg = jnp.minimum(gg, A*m_chol)
                gg = jnp.maximum(gg, -A*m_chol)
                dx = eta * (self.grad_clip[b_id] - jnp.where(clip, 1, 0))
                aux["A_"+str(b_id)] = jnp.exp(jnp.log(A) - dx)

                stat["clip_"+str(b_id)] = clip
                stat["A_"+str(b_id)] = A

            if self.polyak[b_id]:
                m_chol = aux["mass_est_chol_"+str(b_id)]
            else:
                m_chol = aux["mass_chol_"+str(b_id)]

            if self.mass_adapt_method == "chisq":
                m_chol_new = m_chol * \
                    jnp.exp(0.5 * eta * (jnp.square(gg / m_chol) - 1))
            else:
                m_chol_new = jnp.sqrt(
                    (1-eta) * jnp.square(m_chol) + eta * jnp.square(gg))

            if self.polyak[b_id]:
                aux["mass_est_chol_"+str(b_id)] = m_chol_new
                if self.mass_adapt_method == "chisq":
                    aux["mass_chol_"+str(b_id)] = jnp.exp(
                        (1-eta)*jnp.log(aux["mass_chol_"+str(b_id)])
                        + eta*jnp.log(aux["mass_est_chol_"+str(b_id)]))
                else:
                    aux["mass_chol_"+str(b_id)] = \
                        (1-eta)*aux["mass_chol_"+str(b_id)] \
                        + eta*aux["mass_est_chol_"+str(b_id)]
            else:
                aux["mass_chol_"+str(b_id)] = m_chol_new

            if self.grad_mean[b_id]:
                aux["grad_mean_"+str(b_id)] = \
                    (1-eta)*aux["grad_mean_"+str(b_id)] + eta*g

        return smp, aux, stat

    def _initialize_auxiliaries(self, N, burnin, key, initial_sample):
        auxiliary_variables = super()._initialize_auxiliaries(
            N, burnin, key, initial_sample)

        for b_id in [bb
                     for bb, mab in enumerate(self.mass_adapt_blocks)
                     if mab == "diag_hessian"]:
            mi = self.mass_inv[b_id]
            m = 1 / mi
            m_chol = np.sqrt(m)

            auxiliary_variables = {
                **auxiliary_variables,
                "mass_chol_"+str(b_id): m_chol}

            if self.grad_mean[b_id]:
                auxiliary_variables["grad_mean_"+str(b_id)] = \
                    auxiliary_variables["grad"][self.mass_blocks[b_id]]
            if self.polyak[b_id]:
                auxiliary_variables["mass_est_chol_"+str(b_id)] = m_chol
            if self.grad_clip[b_id] is not None:
                dims = self.mass_blocks[b_id]
                auxiliary_variables["A_"+str(b_id)] = \
                    np.full(len(dims), 1.)

        return auxiliary_variables
