""" sampler.py

MCMC sampler base classes.
"""

import logging


import numpy as np
from jax import random
import jax
#import jax.config


jax.config.update("jax_enable_x64", True)


class Chain:
    """
    Base class for MCMC chains.

    Arguments
    ---------
    dimension : int
    logpdf : callable
    initializer : callable
        Given random key, provide initial values for the chain.
    """
    def __init__(self, dimension, logpdf=None, initializer=None):
        self.logpdf = logpdf
        self.dimension = dimension

        if initializer is None:
            initializer = lambda key: np.zeros(self.dimension)
            logging.info("Setting zero initializer.")
        self.initializer = initializer

        self._precompute_aux = []

    def _initialize_auxiliaries(self, N, burnin, key, initial_sample):
        """
        Initialize arrays for auxiliary variables.
        """
        return {}

    def _get_sample(self, x, key, aux):
        """
        Get next sample.
        """
        raise NotImplementedError

    def _adapt(self, n, smp, aux, stat):
        """
        Perform adaptation.
        """
        return smp, aux, stat

    def sample(self,
               N, burnin,
               key=None, seed=None,
               thinning=None, stop_adapt=False,
               save_aux=None, save_stat=None):
        """
        Arguments
        ---------
        N : int
        burnin : int
        key : ndarray
            Key for jax.random. If None, seed must be provided.
        seed : int
            Integer seed for random key.
        thinning : None or int
            If None, returns also burnin samples. Otherwise returns every
            thinning-th sample after burnin period.
        stop_adapt : bool
            If True, stops adaptation after burnin.
        save_aux : iterable
            Names of auxiliary variables to be saved and returned.
        save_stat : iterable
            Names of statistics to be saved and returned.
        """
        self.N = N
        self.burnin = burnin

        if key is None:
            key = random.PRNGKey(seed)

        if save_aux is None:
            save_aux = []
        if save_stat is None:
            save_stat = []
        full_aux = save_aux + self._precompute_aux

        if thinning is None:
            samples = np.zeros((burnin+N, self.dimension))
        else:
            samples = np.zeros((N//thinning, self.dimension))
        statistics = []

        key, *subkeys = random.split(key, 3)
        current_sample = self.initializer(subkeys[0])
        auxiliary_variables = self._initialize_auxiliaries(
            N, burnin, subkeys[1], current_sample)
        for av_label in [avl
                         for avl in save_aux
                         if avl not in self._precompute_aux]:
            if len(auxiliary_variables[av_label].shape) < 1:
                auxiliary_variables[av_label] = \
                    auxiliary_variables[av_label].reshape((1, ))
            auxiliary_variables[av_label] = np.stack(
                [auxiliary_variables[av_label] for _ in range(N+burnin)],
                axis=0)

        if thinning is None:
            samples[0] = current_sample
        for n in range(1, burnin+N):
            smp, aux, stat = self._get_sample(
                current_sample,
                {av_label: av[n-1] if av_label in full_aux else av
                 for av_label, av in auxiliary_variables.items()})

            if not stop_adapt or n < burnin:
                smp, aux, stat = self._adapt(n, smp, aux, stat)

            if "displacement" in save_stat:
                stat["displacement"] = np.linalg.norm(smp-current_sample)
            current_sample = smp

            if thinning is None:
                samples[n] = current_sample
            elif n >= burnin and (N-1-(n-burnin)) % thinning == 0:
                samples[(n-burnin)//thinning] = current_sample

            for av_label, av in auxiliary_variables.items():
                if av_label not in self._precompute_aux:
                    if av_label in save_aux:
                        # Fix: handle both scalars and arrays for auxiliary variables
                        av_value = np.asarray(aux[av_label])
                        if np.isscalar(av[n]) or av_value.shape == ():
                            av[n] = av_value
                        else:
                            av[n, ...] = av_value
                    else:
                        auxiliary_variables[av_label] = aux[av_label]

            # info_strs = [
            # "it: {:5d}".format(n),
            # "displacement: {:8.4f}".format(displacement)]
            #
            # logging.info(" " + "   ".join(info_strs))

            if len(save_stat) > 0:
                statistics.append(
                    {st_label: st
                     for st_label, st in stat.items()
                     if st_label in save_stat})

        return {"samples": samples,
                "auxiliary_variables":
                    {av_label: auxiliary_variables[av_label]
                     for av_label in auxiliary_variables
                     if av_label in save_aux
                     or av_label not in self._precompute_aux},
                "statistics": statistics}
