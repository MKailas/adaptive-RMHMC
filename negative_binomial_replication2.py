import json

import numpy as np
import arviz_stats as azs


burnin_threshold = 10


labels = ["NUTS regular", "NUTS constant term", "NUTS diagonal"]
samples, samples_nomean = {label: [] for label in labels}, {label: [] for label in labels}
n_grad, n_grad_nomean = {label: [] for label in labels}, {label: [] for label in labels}

for seed in range(12340, 12360):
    with open(f"negbin_samples_{seed}.npz", 'rb') as f:
        new_samples = np.load(f, allow_pickle=True)
        for label in labels:
            samples[label].append(new_samples[label])
            n_grad[label].append(new_samples[label+"_n_grad"])

    with open(f"negbin_nomean_samples_{seed}.npz", 'rb') as f:
        new_samples = np.load(f, allow_pickle=True)
        for label in labels:
            samples_nomean[label].append(new_samples[label])
            n_grad_nomean[label].append(new_samples[label+"_n_grad"])

final_nu_means = [np.mean(s[50000:, 1]) for s in samples["NUTS diagonal"]]
final_nu_vars = [np.var(s[50000:, 1]) for s in samples["NUTS diagonal"]]
final_mu_means = [np.mean(s[50000:, 0]) for s in samples["NUTS diagonal"]]
final_mu_vars = [np.var(s[50000:, 0]) for s in samples["NUTS diagonal"]]

final_nu_mean = np.mean(final_nu_means)
final_nu_std = np.sqrt(np.mean(final_nu_vars))
final_mu_mean = np.mean(final_mu_means)
final_mu_std = np.sqrt(np.mean(final_mu_vars))


burnin_end, burnin_end_nomean = {label: [] for label in labels}, {label: [] for label in labels}
for label in labels:
    for s in samples[label]:
        fine = np.logical_and(np.abs(s[:, 0]-final_mu_mean) < burnin_threshold*final_mu_std, np.abs(s[:, 1]-final_nu_mean) < burnin_threshold*final_nu_std)
        for i in range(60000):
            if not fine[59999-i]:
                break
        end = np.minimum(60000-i+100, 60000)
        burnin_end[label].append(int(end))
    for s in samples_nomean[label]:
        fine = np.logical_and(np.abs(s[:, 0]-final_mu_mean) < burnin_threshold*final_mu_std, np.abs(s[:, 1]-final_nu_mean) < burnin_threshold*final_nu_std)
        for i in range(60000):
            if not fine[59999-i]:
                break
        end = np.minimum(60000-i+100, 60000)
        burnin_end_nomean[label].append(int(end))

statistics = {label: {"burnin_end": be} for label, be in burnin_end.items()}
statistics_nomean = {label: {"burnin_end": be} for label, be in burnin_end_nomean.items()}

converged = {label: [(be < 50000) for be in burnin_end[label]] for label in labels}
converged_nomean = {label: [(be < 50000) for be in burnin_end_nomean[label]] for label in labels}

converged_samples = {label: [s[50000:] for i, s in enumerate(samples[label]) if converged[label][i]] for label in labels}
converged_samples_nomean = {label: [s[50000:] for i, s in enumerate(samples_nomean[label]) if converged_nomean[label][i]] for label in labels}
converged_n_grad = {label: [int(np.sum(n[50000:])) for i, n in enumerate(n_grad[label]) if converged[label][i]] for label in labels}
converged_n_grad_nomean = {label: [int(np.sum(n[50000:])) for i, n in enumerate(n_grad_nomean[label]) if converged_nomean[label][i]] for label in labels}
burnin_n_grad = {label: [int(np.sum(n[:be])) for i, (n, be) in enumerate(zip(n_grad[label], burnin_end[label])) if converged[label][i]] for label in labels}
burnin_n_grad_nomean = {label: [int(np.sum(n[:be])) for i, (n, be) in enumerate(zip(n_grad_nomean[label], burnin_end_nomean[label])) if converged_nomean[label][i]] for label in labels}

ess = {label: [float(np.min(azs.ess(s[None, :, :]))) for s in converged_samples[label]] for label in labels}
ess_nomean = {label: [float(np.min(azs.ess(s[None, :, :]))) for s in converged_samples_nomean[label]] for label in labels}

rhat = {label: np.max(azs.rhat(np.asarray(converged_samples[label]))) if len(converged_samples[label]) > 1 else 1000 for label in labels}
rhat_nomean = {label: np.max(azs.rhat(np.asarray(converged_samples_nomean[label]))) if len(converged_samples_nomean[label]) > 1 else 1000 for label in labels}

for label in labels:
    statistics[label]["rhat"] = float(rhat[label])
    statistics[label]["min_ess"] = ess[label]
    statistics[label]["converged_n_grad"] = converged_n_grad[label]
    statistics[label]["burnin_n_grad"] = burnin_n_grad[label]
    statistics_nomean[label]["rhat"] = float(rhat_nomean[label])
    statistics_nomean[label]["min_ess"] = ess_nomean[label]
    statistics_nomean[label]["converged_n_grad"] = converged_n_grad_nomean[label]
    statistics_nomean[label]["burnin_n_grad"] = burnin_n_grad_nomean[label]

with open("negative_binomial_replication.json", 'w') as f:
    json.dump(statistics, f)
with open("negative_binomial_replication_nomean.json", 'w') as f:
    json.dump(statistics_nomean, f)
