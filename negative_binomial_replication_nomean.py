import json

import numpy as np
import jax.random
import arviz_stats as azs

import hmc.sampler as sampler
import hmc.hmc as hmc
from hmc.rnuts import RMNUTS, RMHMC, LogLinearHessianAdaptationMixin, GeneralizedUTurnMixin
import models.negative_binomial


def get_initializer(dimension, std=1.0):
    def initializer(key):
        init_bias = np.array([0., 0.] + [0.]*(dimension-2))
        # init_bias = np.concatenate([np.array([mu_true, np.log(theta_true)]), eta_true])
        return init_bias + std*jax.random.normal(key, shape=(dimension, ))

    return initializer


np.random.seed(1236)

I, n = 50, 5
sigma_eta = 3.
mu_true = 10.
theta_true = 0.5

eta_true = mu_true + sigma_eta * np.random.randn(I)
y = np.random.negative_binomial(theta_true, theta_true / (theta_true + np.exp(eta_true[:, None])), size=(I, n))


dimension = I + 2
model = models.negative_binomial.Model(y, sigma_eta=3., alpha=5.)


NUTS_C = type("NUTS (Classical)", (RMNUTS, hmc.AdaptiveRMAdaptationMixin, LogLinearHessianAdaptationMixin, hmc.DiagonalHessianAdaptationMixin), {})
NUTS_G = type("NUTS (Generalized)", (GeneralizedUTurnMixin, RMNUTS, hmc.AdaptiveRMAdaptationMixin, LogLinearHessianAdaptationMixin, hmc.DiagonalHessianAdaptationMixin), {})
NUTS_ADAPTIVE = type("NUTS (adaptive)",(hmc.NUTS, hmc.AdaptiveRMAdaptationMixin, hmc.DiagonalHessianAdaptationMixin), {})


initial_step = 0.05
init_std = 0.5
mass_blocks = [np.arange(2), np.arange(2, dimension)]
mass_inv = [np.ones(len(mass_blocks[0])), np.ones(len(mass_blocks[1]))]
alpha_0 = 0.9

chain_kwargs = {
    "initializer": get_initializer(dimension, std=init_std),
    "logpdf": model.get_logpdf(),
    "alpha_0": alpha_0,
    "mass_inv": mass_inv,
    "mass_blocks": mass_blocks,
    "mass_adapt_method": "chisq",
    "energy_check": "min-max",
    "block_dependence": [None, mass_blocks[0]],
    "mass_constant_term": [False, False],
    "diag_loglinear_adapt_blocks": [False, True],
    "diag_hessian_adapt_blocks": [True, False],
    "grad_mean": [False, False],
    "polyak": [True, True],
    "grad_clip": [0.1, 0.1],
    "full_statistics": False}

chain_kwargs3 = {
    "initializer": get_initializer(dimension, std=init_std),
    "logpdf": model.get_logpdf(),
    "alpha_0": alpha_0,
    "mass_inv": mass_inv,
    "mass_blocks": mass_blocks,
    "mass_adapt_method": "chisq",
    "energy_check": "min-max",
    "block_dependence": [None, mass_blocks[0]],
    "mass_constant_term": [False, True],
    "diag_loglinear_adapt_blocks": [False, True],
    "diag_hessian_adapt_blocks": [True, False],
    "grad_mean": [False, False],
    "polyak": [True, True],
    "grad_clip": [0.1, 0.1],
    "full_statistics": False}

chain_kwargs_adaptive = {
    "initializer": get_initializer(dimension, std=init_std),
    "logpdf": model.get_logpdf(),
    "alpha_0": alpha_0,
    "mass_adapt_method": "chisq",
    "energy_check": "min-max",
    "diag_hessian_adapt_blocks": [True],
    "grad_mean": [False],
    "polyak": [True],
    "grad_clip": [0.1],
    "full_statistics": False
}

chain_nuts_c = NUTS_C(initial_step, dimension, **chain_kwargs)
chain_nuts_c3 = NUTS_C(initial_step, dimension, **chain_kwargs3)
chain_nuts_diag = NUTS_ADAPTIVE(initial_step, dimension, **chain_kwargs_adaptive)


N = 50000
burnin = 10000

sample_kwargs = {"N": N, "burnin": burnin,
                 "save_aux": ["step", "H"],
                 "save_stat": ["n_grad", "divergent"]}

labels = ["NUTS regular", "NUTS constant term", "NUTS diagonal"]
statistics = {label:
              {"ess_nu_raw": [], "ess_mu": [], "min_ess_eta": [], "avg_ess_eta": [], "n_grad": [], "divergent": []}
              for label in labels}
samples = {label: [] for label in labels}

for seed in range(12340, 12360):
    result_nuts_c = chain_nuts_c.sample(**sample_kwargs, seed=seed)
    result_nuts_c3 = chain_nuts_c3.sample(**sample_kwargs, seed=seed)
    result_nuts_diag = chain_nuts_diag.sample(**sample_kwargs, seed=seed)
    results = [result_nuts_c, result_nuts_c3, result_nuts_diag]

    n_grad = [np.concatenate([np.array([1]), np.array([stat["n_grad"] for stat in res["statistics"]])]) for res in results]

    with open(f"negbin_nomean_samples_{seed}.npz", 'wb') as f:
        np.savez(f, **{label: res["samples"]  for res, label in zip(results, labels)}, **{label+"_n_grad": ng for ng, label in zip(n_grad, labels)})
