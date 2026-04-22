""" lgcp_ss.py

Log-gaussian Cox process with spike-and-slab for explanatory fields.
"""

from functools import partial
import logging


import numpy as np
try:
    import jax.numpy as jnp
    from jax import jit, grad
    from jax import random
    from jax.scipy.linalg import solve_triangular, solve
    from jax.scipy.special import logit
    import jax.lax
except ModuleNotFoundError:
    logging.warning("JAX not loaded.")
from scipy.interpolate import \
    LinearNDInterpolator, NearestNDInterpolator, interp1d
from scipy.optimize import minimize


from .base import BaseModel
from hmc.sampler import Chain
from .gp.cov import Exponential, Matern32, _log1pexp


def _fill_triangular(x):
    n = np.int64(0.5*(-1 + np.sqrt(1 + 8*x.shape[0])))

    L = jnp.concatenate([x[n:], x[::-1]]).reshape((n, n))

    return L * jnp.tri(n)


class Interpolator:
    """
    Linear interpolation in the convex hull, nearest-neighbor on the outside.

    Arguments
    ---------
    nodes : array
    data : array
    """

    def __init__(self, nodes, data):
        try:
            self._linear_interpolator = LinearNDInterpolator(nodes, data)
            self._nn_interpolator = NearestNDInterpolator(nodes, data)
        except ValueError:
            self._linear_interpolator = interp1d(nodes.flatten(), data, axis=0)

    def __call__(self, x):
        values = self._linear_interpolator(x)

        values_nan = np.any(np.isnan(values), axis=1)
        if np.any(values_nan):
            values[values_nan] = self._nn_interpolator(x[values_nan])

        return values


class Model(BaseModel):
    """
    Log-gaussian Cox process with spike-and-slab for explanatory fields.

    Arguments
    ---------
    data : array
        Coordinates of observations.
    nodes : array
        Integration nodes.
    z : array
        Coordinates of inducing points.
    sigma_hyperprior : gp.Prior
    ls_hyperprior : gp.Prior
    X_data : array
        Explanatory fields at data point.
    X_nodes : array
        Explanatory fields at integration nodes.
    data_weight : array or None
        Counts of observations. If None, all set to 1.
    node_weight : array or None
        Areas of integration nodes. If None, all set to 1 / #nodes.
    covariance : str
        "Exponential" or "Matern32"
    """

    def __init__(self,
                 data, nodes, z,
                 sigma_hyperprior, ls_hyperprior,
                 X_data, X_nodes,
                 mean_beta, sigma_beta,
                 spike_p=0.5,
                 pseudo_prior_shrinkage=None,
                 data_weight=None, node_weight=None,
                 covariance="Exponential"):
        self.data, self.nodes, self.z = data, nodes, z
        self.N, self.dimension = data.shape
        self.n_nodes = nodes.shape[0]
        self.K = z.shape[0]
        assert nodes.shape[1] == self.dimension
        assert z.shape[1] == self.dimension

        self.sigma_hyperprior, self.ls_hyperprior = \
            sigma_hyperprior, ls_hyperprior

        self.X_data, self.X_nodes = X_data, X_nodes
        self.n_beta = X_data.shape[1]
        assert X_nodes.shape[1] == self.n_beta

        self.mean_beta, self.sigma_beta = mean_beta, sigma_beta
        self.spike_p = np.asarray(spike_p)
        if self.spike_p.shape[0] != self.n_beta:
            self.spike_p = np.ones(self.n_beta) * self.spike_p

        self.pseudo_prior_shrinkage = pseudo_prior_shrinkage

        self.data_weight, self.node_weight = data_weight, node_weight

        if covariance == "Exponential":
            self.cov = Exponential()
        elif covariance == "Matern32":
            self.cov = Matern32()

    def _get_parameters(self, parameters):
        beta = parameters[:self.n_beta]
        hp = parameters[self.n_beta:self.n_beta+2]
        g_z = parameters[-self.K:]

        return beta, hp, g_z

    def get_logpdf(self):
        def logpdf(parameters, switches):
            beta, hp, g_z = self._get_parameters(parameters)

            K_zz = self.cov(self.z, self.z, hp)
            K_dz = self.cov(self.data, self.z, hp)
            K_nz = self.cov(self.nodes, self.z, hp)
            chol_zz = jnp.linalg.cholesky(K_zz)

            # Compute GP means
            Litg = solve_triangular(chol_zz.T, g_z, lower=False)
            mu_d = jnp.matmul(K_dz, Litg)
            mu_n = jnp.matmul(K_nz, Litg)

            # Compute GP variance at nodes
            U = solve_triangular(chol_zz, K_nz.T, lower=True)
            sigma2_n = self.cov.diag(self.nodes, hp) \
                - jnp.sum(jnp.square(U), axis=0)

            # Data log-likelihood
            if self.data_weight is None:
                lpdf = jnp.sum(
                    jnp.sum(self.X_data*beta*switches, axis=1) + mu_d)
            else:
                lpdf = jnp.sum(
                    self.data_weight
                    * (jnp.sum(self.X_data*beta*switches, axis=1) + mu_d))

            # Volume log-likelihood
            if self.node_weight is None:
                lpdf -= jnp.sum(jnp.exp(
                    jnp.sum(self.X_nodes*beta*switches, axis=1)
                    + mu_n + 0.5*sigma2_n)) / self.n_nodes
            else:
                lpdf -= jnp.sum(
                    jnp.exp(
                        jnp.sum(self.X_nodes*beta*switches, axis=1)
                        + mu_n + 0.5*sigma2_n)
                    * self.node_weight)

            # GP prior
            lpdf -= 0.5*jnp.sum(jnp.square(g_z))

            # GP hyperpriors
            lpdf += self.sigma_hyperprior(hp[0])
            lpdf += self.ls_hyperprior(hp[1])

            # Beta prior
            if self.pseudo_prior_shrinkage is None:
                lpdf -= 0.5*jnp.sum(
                    jnp.square(beta-self.mean_beta)
                    / jnp.square(self.sigma_beta))
            else:
                sigma = jnp.where(
                    switches > 0.,
                    self.sigma_beta,
                    self.sigma_beta / self.pseudo_prior_shrinkage)
                lpdf -= 0.5*jnp.sum(
                    jnp.square(beta-self.mean_beta) / jnp.square(sigma))

            return lpdf

        return logpdf

    def get_neg_elbo(self, covariate_noise=0.):
        def neg_elbo(parameters):
            beta, hp, g_z_mean = self._get_parameters(
                parameters[:self.n_beta+2+self.K])
            chol_size = self.K*(self.K+1)//2
            z_size = self.K*self.dimension
            g_z_chol = parameters[-z_size-chol_size:-z_size]
            g_z_chol = _fill_triangular(g_z_chol)
            z = parameters[-z_size:].reshape((self.K, self.dimension))

            K_zz = self.cov(z, z, hp)
            K_dz = self.cov(self.data, z, hp)
            K_nz = self.cov(self.nodes, z, hp)
            chol_zz = jnp.linalg.cholesky(K_zz)

            # Compute GP means
            Litg = solve_triangular(chol_zz.T, g_z_mean, lower=False)
            mu_d = jnp.matmul(K_dz, Litg)
            mu_n = jnp.matmul(K_nz, Litg)

            # Compute GP variance at nodes
            U = solve_triangular(chol_zz, K_nz.T, lower=True)
            V = solve_triangular(chol_zz.T, U, lower=False)
            W = jnp.matmul(g_z_chol.T, V)
            sigma2_n = self.cov.diag(self.nodes, hp) \
                - jnp.sum(jnp.square(U), axis=0) \
                + jnp.sum(jnp.square(W), axis=0)

            if covariate_noise > 0.:
                # Compute covariate projections to inducing points
                active_X = np.where(self.spike_p > 0.)[0]
                active_X_nodes = self.X_nodes[:, active_X]
                KznKnz = jnp.matmul(K_nz.T, K_nz)
                KznX = jnp.matmul(K_nz.T, active_X_nodes)
                KznKnziKznXn = solve(KznKnz, KznX, sym_pos=True)
                # PX_d = jnp.matmul(K_dz, KznKnziKznXn)
                PX_n = jnp.matmul(K_nz, KznKnziKznXn)
                PX_z = jnp.matmul(chol_zz.T, KznKnziKznXn)

            # Data log-likelihood
            if self.data_weight is None:
                elbo = jnp.sum(
                    jnp.sum(self.X_data*beta, axis=1) + mu_d)
            else:
                elbo = jnp.sum(
                    self.data_weight
                    * (jnp.sum(self.X_data*beta, axis=1) + mu_d))

            # Volume log-likelihood
            log_node_ll = jnp.sum(self.X_nodes*beta, axis=1) \
                + mu_n + 0.5*sigma2_n
            max_node_ll = jnp.max(log_node_ll)
            if self.node_weight is None:
                elbo -= jnp.exp(max_node_ll) \
                    * jnp.sum(jnp.exp(log_node_ll - max_node_ll)) \
                    / self.n_nodes
            else:
                elbo -= jnp.exp(max_node_ll) \
                    * jnp.sum(jnp.exp(log_node_ll - max_node_ll)) \
                    * self.node_weight

            # GP prior
            elbo -= 0.5*jnp.sum(jnp.square(g_z_mean))
            elbo += jnp.sum(jnp.log(jnp.abs(jnp.diag(g_z_chol))))
            elbo -= 0.5*jnp.sum(jnp.square(g_z_chol))

            # GP hyperpriors
            elbo += self.sigma_hyperprior(hp[0])
            elbo += self.ls_hyperprior(hp[1])

            # Beta prior
            elbo -= 0.5*jnp.sum(
                jnp.square(beta-self.mean_beta) / self.sigma_beta**2)

            if covariate_noise > 0.:
                # Fit covariates
                if self.node_weight is None:
                    elbo -= 0.5*jnp.sum(
                        jnp.square(PX_n-active_X_nodes) / covariate_noise**2) \
                        / self.n_nodes
                    elbo -= 0.5*len(active_X)*jnp.sum(
                        sigma2_n / covariate_noise**2) \
                        / self.n_nodes
                else:
                    elbo -= 0.5*jnp.sum(
                        jnp.square(PX_n-active_X_nodes) / covariate_noise**2) \
                        * self.node_weight
                    elbo -= 0.5*len(active_X)*jnp.sum(
                        sigma2_n / covariate_noise**2) \
                        * self.node_weight

                elbo -= 0.5*jnp.sum(jnp.square(PX_z))

            return -elbo

        return neg_elbo

    def optimize_inducing_points(self, initial_parameters, covariate_noise=0.):
        """
        Optimizes the locations of inducing points z.

        Starts from self.z and stores results there.

        Arguments
        ---------
        initial_parameters : array
            Concatenated vector of values for beta, GP hyperparameters and g_z.
        """
        flat_tri_eye = np.zeros(self.K*(self.K+1)//2)
        flat_tri_eye[::self.K+1] = 1
        flat_tri_eye[self.K::self.K+1] = 1

        init_par = np.concatenate(
            [initial_parameters, flat_tri_eye, self.z.flatten()])

        target = jit(self.get_neg_elbo(covariate_noise))
        grad_target = jit(grad(target))

        res = minimize(
            target,
            init_par,
            method='L-BFGS-B',
            jac=lambda x: np.array(grad_target(x)))

        self.vi_result = {
            'beta': res.x[:self.n_beta],
            'hp': res.x[self.n_beta:self.n_beta+2],
            'mu_g_z': res.x[self.n_beta+2:self.n_beta+2+self.K],
            'chol_g_z': _fill_triangular(
                res.x[self.n_beta+2+self.K:-self.K*self.dimension]),
            'elbo': -res.fun}

        self.z = res.x[-self.K*self.dimension:].reshape((self.K, -1))

        if res.success:
            logging.info(res.message)
        else:
            logging.warning(res.message)

        return res.success

    def transform(self, smp):
        beta = smp[:, :self.n_beta]
        sigma = _log1pexp(smp[:, self.n_beta])
        ls = _log1pexp(smp[:, self.n_beta+1])
        g_z = smp[:, self.n_beta+2:-self.n_beta]
        switches = smp[:, -self.n_beta:]

        h_z = np.zeros((smp.shape[0], self.K))
        for i, (hp, g) in enumerate(
                zip(smp[:, self.n_beta:self.n_beta+2], g_z)):
            chol = np.linalg.cholesky(self.cov(self.z, self.z, hp))
            h_z[i] = np.matmul(chol, g)

        return beta, sigma, ls, h_z, switches

    @partial(jit, static_argnums=(0, ))
    def predict(self, parameters, x, X_x):
        """
        Predict mean and variance in new points.

        Arguments
        ---------
        parameters : array
            As returned by the sampler.
        x : array
            New points.
        X_x : array
            Covariates at new points, e.g. as returned by Interpolator.
        """
        beta, hp, g_z = self._get_parameters(parameters[:-self.n_beta])
        switches = parameters[-self.n_beta:]

        K_zz = self.cov(self.z, self.z, hp)
        K_xz = self.cov(x, self.z, hp)
        chol_zz = jnp.linalg.cholesky(K_zz)

        # Mean prediction
        Litg = solve_triangular(chol_zz.T, g_z, lower=False)
        mu_x = jnp.matmul(K_xz, Litg) \
            + jnp.sum(X_x*beta*switches, axis=1)

        # Variance prediction
        U = solve_triangular(chol_zz, K_xz.T, lower=True)
        sigma2_x = self.cov.diag(x, hp) \
            - jnp.sum(jnp.square(U), axis=0)

        return mu_x, sigma2_x

    @partial(jit, static_argnums=(0, ))
    def predict_vi(self, x, X_x):
        """
        Predict mean and variance in new points based on variational inference.

        Arguments
        ---------
        x : array
            New points.
        X_x : array
            Covariates at new points, e.g. as returned by Interpolator.
        """
        K_zz = self.cov(self.z, self.z, self.vi_result["hp"])
        K_xz = self.cov(x, self.z, self.vi_result["hp"])
        chol_zz = jnp.linalg.cholesky(K_zz)

        # Mean prediction
        Litg = solve_triangular(
            chol_zz.T, self.vi_result["mu_g_z"], lower=False)
        mu_x = jnp.matmul(K_xz, Litg) \
            + jnp.sum(X_x*self.vi_result["beta"], axis=1)

        # Variance prediction
        U = solve_triangular(chol_zz, K_xz.T, lower=True)
        V = solve_triangular(chol_zz.T, U, lower=False)
        W = jnp.matmul(self.vi_result["chol_g_z"].T, V)
        sigma2_x = self.cov.diag(x, self.vi_result["hp"]) \
            - jnp.sum(jnp.square(U), axis=0) \
            + jnp.sum(jnp.square(W), axis=0)

        return mu_x, sigma2_x


class Sampler(Chain):
    """
    Gibbs sampler for class labels.

    Arguments
    ---------
    model : models.lgcp_ss.Model
    """

    def __init__(self, model, **kwargs):
        self.model = model
        super().__init__(model.n_beta, **kwargs)

        self._precompute_aux.append("u")

    def _initialize_auxiliaries(self, N, burnin, key, initial_sample):
        auxiliary_variables = {
            "u": np.asarray(
                random.uniform(key, shape=(burnin+N, self.model.n_beta)))}

        return auxiliary_variables

    def _logpdf(self, beta, switches, mu_d, mu_n, sigma2_n):
        if self.model.data_weight is None:
            lpdf = jnp.sum(
                jnp.sum(self.model.X_data*beta*switches, axis=1) + mu_d)
        else:
            lpdf = jnp.sum(
                self.model.data_weight
                * (jnp.sum(self.model.X_data*beta*switches, axis=1) + mu_d))

        # Volume log-likelihood
        if self.model.node_weight is None:
            lpdf -= jnp.sum(jnp.exp(
                jnp.sum(self.model.X_nodes*beta*switches, axis=1)
                + mu_n + 0.5*sigma2_n)) / self.model.n_nodes
        else:
            lpdf -= jnp.sum(
                jnp.exp(
                    jnp.sum(self.model.X_nodes*beta*switches, axis=1)
                    + mu_n + 0.5*sigma2_n)
                * self.model.node_weight)

        return lpdf

    @partial(jit, static_argnums=(0, ))
    def _get_sample(self, switches, aux):
        parameters = aux["logpdf_args"][0]

        stat = {}

        beta, hp, g_z = self.model._get_parameters(parameters)

        K_zz = self.model.cov(self.model.z, self.model.z, hp)
        K_dz = self.model.cov(self.model.data, self.model.z, hp)
        K_nz = self.model.cov(self.model.nodes, self.model.z, hp)
        chol_zz = jnp.linalg.cholesky(K_zz)

        # Compute GP means
        Litg = solve_triangular(chol_zz.T, g_z, lower=False)
        mu_d = jnp.matmul(K_dz, Litg)
        mu_n = jnp.matmul(K_nz, Litg)

        # Compute GP variance at nodes
        U = solve_triangular(chol_zz, K_nz.T, lower=True)
        sigma2_n = self.model.cov.diag(self.model.nodes, hp) \
            - jnp.sum(jnp.square(U), axis=0)

        # Compute covariate projections to inducing points
        active_X = np.where(self.model.spike_p > 0.)[0]
        active_X_nodes = self.model.X_nodes[:, active_X]
        KznKnz = jnp.matmul(K_nz.T, K_nz)
        KznX = jnp.matmul(K_nz.T, active_X_nodes)
        KznKnziKznXn = solve(KznKnz, KznX, sym_pos=True)
        PX_d = jnp.matmul(K_dz, KznKnziKznXn)
        PX_n = jnp.matmul(K_nz, KznKnziKznXn)
        PX_z = jnp.matmul(chol_zz.T, KznKnziKznXn)

        smp = switches
        thresholds = jnp.zeros(self.model.n_beta)

        for j, i in enumerate(active_X):
            switch_0 = smp.at[i].set(0.)
            switch_1 = smp.at[i].set(1.)

            mu_d_0, mu_n_0, g_z_0, mu_d_1, mu_n_1, g_z_1 = jax.lax.cond(
                smp[i] < 1.,
                lambda _:
                    (mu_d, mu_n, g_z,
                     mu_d - beta[i]*PX_d[:, j], mu_n - beta[i]*PX_n[:, j],
                     g_z - beta[i]*PX_z[:, j]),
                lambda _:
                    (mu_d + beta[i]*PX_d[:, j], mu_n + beta[i]*PX_n[:, j],
                     g_z + beta[i]*PX_z[:, j],
                     mu_d, mu_n, g_z),
                operand=None)

            lpdf_0 = self._logpdf(beta, switch_0, mu_d_0, mu_n_0, sigma2_n)
            lpdf_1 = self._logpdf(beta, switch_1, mu_d_1, mu_n_1, sigma2_n)
            log_diff = \
                lpdf_1 - lpdf_0 - logit(self.model.spike_p[i]) \
                + 0.5 * jnp.sum(-jnp.square(g_z_1) + jnp.square(g_z_0))
            if self.model.pseudo_prior_shrinkage is not None:
                log_diff -= 0.5 \
                    * jnp.square(beta[i] - self.model.mean_beta[i]) \
                    / jnp.square(self.model.sigma_beta[i]) * (
                        1 - jnp.square(self.model.pseudo_prior_shrinkage))
            thresholds = thresholds.at[i].set(
                -jnp.maximum(log_diff, 0.)
                - jnp.log1p(jnp.exp(-jnp.abs(log_diff))))

            smp, g_z = jax.lax.cond(
                jnp.log(aux["u"][i]) < thresholds[i],
                lambda _: (switch_0, g_z_0),
                lambda _: (switch_1, g_z_1),
                operand=None)

        aux["prev_sample"] = jnp.concatenate([beta, hp, g_z])

        stat["thresholds"] = thresholds

        return smp, aux, stat
