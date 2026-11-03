import json

import numpy as np
import jax.random
import arviz_stats as azs

import hmc.sampler as sampler
import hmc.hmc as hmc
from hmc.rnuts import RMNUTS, SparseLogLinearHessianAdaptationMixin, GeneralizedUTurnMixin
import models.horseshoe


def get_initializer(dimension, std=1.0):
    def initializer(key):
        init_bias = np.zeros(dimension)
        return init_bias + std*jax.random.normal(key, shape=(dimension, ))

    return initializer


dimension = 50
active = 5
N = 200

rho = 0.8
beta_true = 1.

X_cov = (1-rho)*np.eye(dimension) + np.full((dimension, dimension), rho)

np.random.seed(7070)
X = np.matmul(np.linalg.cholesky(X_cov), np.random.randn(N, dimension).T).T
logit_p = np.matmul(X[:, :active], np.full((active, ), beta_true))
p = 1 / (1 + np.exp(-logit_p))
y = np.random.binomial(1, p)
y = 2*y - 1


model = models.horseshoe.Model(X, y, noncentered=False)
NUTS_G = type("NUTS (Generalized)", (GeneralizedUTurnMixin, RMNUTS, hmc.AdaptiveRMAdaptationMixin, SparseLogLinearHessianAdaptationMixin, hmc.DiagonalHessianAdaptationMixin), {})
NUTS_ADAPTIVE = type("NUTS (adaptive)",(hmc.NUTS, hmc.AdaptiveRMAdaptationMixin, hmc.DiagonalHessianAdaptationMixin), {})


initial_step = 0.05
init_std = 0.5
mass_blocks = [np.arange(2*dimension, 2*dimension+1), np.arange(dimension), np.arange(dimension, 2*dimension)]
mass_inv = [np.ones(1), np.ones(dimension), np.ones(dimension)]
alpha_0 = 0.9

chain_kwargs_block_add = {
    "initializer": get_initializer(2*dimension+1, std=init_std),
    "logpdf": model.get_logpdf(),
    "alpha_0": alpha_0,
    "max_depth": 10,
    "mass_inv": mass_inv,
    "mass_blocks": mass_blocks,
    "mass_adapt_method": "chisq",
    "energy_check": "min-max",
    "block_dependence": [None, None, mass_blocks[1]],
    "sparse_loglinear_adapt_blocks": [False, False, True],
    "mass_constant_term": [False, False, True],
    "diag_hessian_adapt_blocks": [True, True, False],
    "grad_mean": [True, True, True],
    "polyak": [True, True, True],
    "grad_clip": [0.1, 0.1, 0.1],
    "full_statistics": False}
chain_kwargs_block = {
    "initializer": get_initializer(2*dimension+1, std=init_std),
    "logpdf": model.get_logpdf(),
    "alpha_0": alpha_0,
    "max_depth": 10,
    "mass_inv": mass_inv,
    "mass_blocks": mass_blocks,
    "mass_adapt_method": "chisq",
    "energy_check": "min-max",
    "block_dependence": [None, None, mass_blocks[1]],
    "sparse_loglinear_adapt_blocks": [False, False, True],
    "mass_constant_term": [False, False, False],
    "diag_hessian_adapt_blocks": [True, True, False],
    "grad_mean": [True, True, True],
    "polyak": [True, True, True],
    "grad_clip": [0.1, 0.1, 0.1],
    "full_statistics": False}

chain_kwargs_adaptive = {
    "initializer": get_initializer(2*dimension+1, std=init_std),
    "logpdf": model.get_logpdf(),
    "alpha_0": alpha_0,
    "energy_check": "min-max",
    "max_depth": 10,
    "mass_adapt_method": "chisq",
    "diag_hessian_adapt_blocks": [True],
    "grad_mean": [True],
    "polyak": [True],
    "grad_clip": [0.1],
    "full_statistics": False
}

chain_nuts_g_block_add = NUTS_G(initial_step, 2*dimension+1,  **chain_kwargs_block_add)
chain_nuts_g_block = NUTS_G(initial_step, 2*dimension+1, **chain_kwargs_block)
chain_nuts_diag = NUTS_ADAPTIVE(initial_step, 2*dimension+1, **chain_kwargs_adaptive)


N = 50000
burnin = 10000

sample_kwargs_add = {"N": N, "burnin": burnin,
                 "save_stat": ["n_grad", "divergent"]}
sample_kwargs = {"N": N, "burnin": burnin,
                 "save_stat": ["n_grad", "divergent"]}
sample_diag = {"N": N, "burnin": burnin,
                 "save_stat": ["n_grad", "divergent"]}

labels = ["blocksumexp", "blockexp", "diagonal"]
statistics = {label: {"min_ess": [], "n_grad": [], "divergent": []} for label in labels}
samples = {label: [] for label in labels}

for seed in range(1230, 1240):
    result_blocksumexp = chain_nuts_g_block_add.sample(**sample_kwargs_add, seed=seed)
    result_blockexp = chain_nuts_g_block.sample(**sample_kwargs, seed=seed)
    result_diagonal = chain_nuts_diag.sample(**sample_diag, seed=seed)
    results = [result_blocksumexp, result_blockexp, result_diagonal]

    for res, label in zip(results, labels):
        samples[label].append(res["samples"])

    for res, label in zip(results, labels):
        ess = np.min(azs.ess(res["samples"][None, :, :]))
        n_grad = np.sum(np.concatenate([np.array([1]), np.array([stat["n_grad"] for stat in res["statistics"]])]))
        divergent = np.sum(np.concatenate([np.array([False]), np.array([stat["divergent"] for stat in res["statistics"]])]))

        statistics[label]["min_ess"].append(float(ess))
        statistics[label]["n_grad"].append(int(n_grad))
        statistics[label]["divergent"].append(int(divergent))

        with open("horseshoe_replication.json", 'w') as f:
            json.dump(statistics, f)

for label in labels:
    r_hat = azs.rhat(np.asarray(samples[label]))
    statistics[label]["r_hat"] = float(np.max(r_hat))

with open("horseshoe_replication.json", 'w') as f:
    json.dump(statistics, f)
