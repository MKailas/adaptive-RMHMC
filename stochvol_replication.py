import json

import numpy as np
import jax.random
import arviz_stats as azs

import hmc.sampler as sampler
import hmc.hmc as hmc
from hmc.rnuts import RMNUTS, RMHMC, LogLinearHessianAdaptationMixin, GeneralizedUTurnMixin
import models.stochvol


def get_initializer(dimension, std=1.0):
    def initializer(key):
        init_bias = np.zeros(dimension)
        return init_bias + std*jax.random.normal(key, shape=(dimension, ))

    return initializer


y = np.loadtxt("models/data/sp40.csv")
T = y.shape[0]
model = models.stochvol.Model(
    y,
    phi_prior_alpha=0., phi_prior_beta=2.,
    sigma2_prior_alpha=4., sigma2_prior_beta=4.,
    log_kappa_mean=-2.0, log_kappa_std=1.0)


NUTS = type("NUTS", (RMNUTS, hmc.AdaptiveRMAdaptationMixin, LogLinearHessianAdaptationMixin, hmc.DiagonalHessianAdaptationMixin), {})
NUTS_G = type("NUTS_G", (GeneralizedUTurnMixin, RMNUTS, hmc.AdaptiveRMAdaptationMixin, LogLinearHessianAdaptationMixin, hmc.DiagonalHessianAdaptationMixin), {})
NUTS_ADAPTIVE = type("NUTS (DIAGONAL)",(hmc.NUTS, hmc.AdaptiveRMAdaptationMixin, hmc.DiagonalHessianAdaptationMixin), {})
NUTS_NOADAPTIVE = type("NUTS (UNIT DIAGONAL)",(hmc.NUTS, hmc.AdaptiveRMAdaptationMixin), {})


initial_step = 0.05
init_std = 0.5
alpha_0 = 0.9
mass_blocks = [np.asarray([1]), np.asarray([0, 2]), np.arange(3, T+3)]
mass_inv = [np.ones(1), np.ones(2), np.ones(T)]

chain_kwargs = {
    "initializer": get_initializer(3+T, std=init_std),
    "logpdf": model.get_logpdf(),
    "mass_inv": mass_inv,
    "mass_blocks": mass_blocks,
    "mass_adapt_method": "chisq",
    "max_depth": 10,
    "block_dependence": [None, np.asarray([0, 2]), np.asarray([0, 1, 2])],
    "diag_loglinear_adapt_blocks": [False, True, True],
    "mass_constant_term": [False, True, True],
    "diag_hessian_adapt_blocks": [True, False, False],
    "grad_mean": [True, True, True],
    "polyak": [True, True, True],
    "grad_clip": [0.1, 0.1, 0.1],
    "full_statistics": False}
chain_kwargs_adaptive = {
    "initializer": get_initializer(3+T, std=init_std),
    "max_depth": 10,
    "logpdf": model.get_logpdf(),
    "mass_adapt_method": "chisq",
    "diag_hessian_adapt_blocks": [True],
    "grad_mean": [True],
    "polyak": [True],
    "grad_clip": [0.1],
    "full_statistics": False
}
chain_kwargs_noadaptive = {
    "initializer": get_initializer(3+T, std=init_std),
    "max_depth": 10,
    "logpdf": model.get_logpdf(),
            "full_statistics": False
}

nuts_kwargs = {
    "alpha_0": alpha_0,
    "energy_check": "min-max"}
chain_kwargs_nuts_classic = {
    "initializer": get_initializer(3+T, std=init_std),
    "max_depth": 10,
    "logpdf": model.get_logpdf(),
    "full_statistics": False
}

chain_nuts_c = NUTS(initial_step, 3+T, **chain_kwargs, **nuts_kwargs)
chain_nuts_g = NUTS_G(initial_step, 3+T, **chain_kwargs, **nuts_kwargs)
chain_nuts_diag = NUTS_ADAPTIVE(initial_step, 3+T, **chain_kwargs_adaptive, **nuts_kwargs)
chain_nuts_noadaptive = NUTS_NOADAPTIVE(initial_step, 3+T, **chain_kwargs_noadaptive, **nuts_kwargs)


N = 50000
burnin = 10000

sample_kwargs_add = {"N": N, "burnin": burnin,
                 "save_stat": ["n_grad", "divergent"]}
sample_kwargs = {"N": N, "burnin": burnin,
                 "save_stat": ["n_grad", "divergent"]}
sample_diag = {"N": N, "burnin": burnin,
                 "save_stat": ["n_grad", "divergent"]}

labels = ["nuts_g", "nuts_c", "diag", "fixed"]
statistics = {label:
              {"ess_kappa_raw": [], "ess_phi_raw": [], "ess_sigma2_raw": [], "min_ess_x": [], "avg_ess_x": [], "n_grad": [], "divergent": []}
              for label in labels}
samples = {label: [] for label in labels}

for seed in range(12340, 12350):
    result_nuts_g = chain_nuts_g.sample(**sample_kwargs_add, seed=seed)
    result_nuts_c = chain_nuts_c.sample(**sample_kwargs, seed=seed)
    result_diag = chain_nuts_diag.sample(**sample_diag, seed=seed)
    result_noadaptive = chain_nuts_noadaptive.sample(**sample_diag, seed=seed)
    results = [result_nuts_g, result_nuts_c, result_diag, result_noadaptive]

    with open(f"stochvol_samples_{seed}.npz", 'wb') as f:
        np.savez(f, **{label: res["samples"] for res, label in zip(results, labels)})
    # for res, label in zip(results, labels):
        # samples[label].append(res["samples"])

    for res, label in zip(results, labels):
        ess = azs.ess(res["samples"][None, :, :])
        ess_kappa_raw, ess_phi_raw, ess_sigma2_raw = ess[0], ess[1], ess[2]
        min_ess_x, avg_ess_x = np.min(ess[3:]), np.mean(ess[3:])
        n_grad = np.sum(np.concatenate([np.array([1]), np.array([stat["n_grad"] for stat in res["statistics"]])]))
        divergent = np.sum(np.concatenate([np.array([False]), np.array([stat["divergent"] for stat in res["statistics"]])]))

        statistics[label]["ess_kappa_raw"].append(float(ess_kappa_raw))
        statistics[label]["ess_phi_raw"].append(float(ess_phi_raw))
        statistics[label]["ess_sigma2_raw"].append(float(ess_sigma2_raw))
        statistics[label]["min_ess_x"].append(float(min_ess_x))
        statistics[label]["avg_ess_x"].append(float(avg_ess_x))
        statistics[label]["n_grad"].append(int(n_grad))
        statistics[label]["divergent"].append(int(divergent))

        with open("stochvol_replication.json", 'w') as f:
            json.dump(statistics, f)

del result_nuts_g, result_nuts_c, result_diag, result_noadaptive

for label in labels:
    for seed in range(12340, 12350):
        with open(f"stochvol_samples_{seed}.npz", 'rb') as f:
            npz = np.load(f)
            samples[label].append(npz[label])

    r_hat = azs.rhat(np.asarray(samples[label]))
    statistics[label]["r_hat"] = float(np.max(r_hat))

    del samples[label]

with open("stochvol_replication.json", 'w') as f:
    json.dump(statistics, f)
