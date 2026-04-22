""" mwg.py

Block sampler for Metropolis-within-Gibbs sampling.
"""

from functools import partial


import numpy as np
from jax import random


from .sampler import Chain


class BlockSampler(Chain):
    """
    Block sampler.

    Arguments
    ---------
    blocks : list
        List of slices, indicating dimensions in each coordinate block.
    samplers : list
        List of Chain objects.
    """
    def __init__(self,
                 dimension,
                 blocks, samplers,
                 **kwargs):
        super().__init__(dimension, **kwargs)

        self.blocks = blocks
        self.samplers = samplers

        assert len(self.blocks) == len(self.samplers)

        self._precompute_aux = [
            "block_"+str(s_id)+"_"+av_label
            for s_id, sampler in enumerate(samplers)
            for av_label in sampler._precompute_aux]

    def sample(self, *args, **kwargs):
        self._precompute()

        return super().sample(*args, **kwargs)

    def _precompute(self):
        def logpdf(x, *args, s_id=0):
            return self.logpdf(*args[:s_id], x, *args[s_id:])

        for s_id, sampler in enumerate(self.samplers):
            sampler.logpdf = partial(logpdf, s_id=s_id)

            try:
                sampler._precompute()
            except AttributeError:
                pass

    def _initialize_auxiliaries(self, N, burnin, key, initial_sample):
        auxiliary_variables = {}
        keys = random.split(key, len(self.samplers))
        smp = [initial_sample[dims] for dims in self.blocks]

        for s_id, dims in enumerate(self.blocks):
            sampler = self.samplers[s_id]

            aux = sampler._initialize_auxiliaries(
                N, burnin, keys[s_id], (smp[s_id], smp[:s_id]+smp[s_id+1:]))
            aux = {"block_"+str(s_id)+"_"+av_label: av
                   for av_label, av in aux.items()}

            auxiliary_variables = {**auxiliary_variables, **aux}

        return auxiliary_variables

    def _get_sample(self, smp, aux):
        smp = [smp[dims] for dims in self.blocks]
        stat = {}

        for s_id, sampler in enumerate(self.samplers):
            s_aux = {'_'.join(av_label.split('_')[2:]): av
                     for av_label, av in aux.items()
                     if "block_"+str(s_id) in av_label}
            s_aux["logpdf_args"] = smp[:s_id] + smp[s_id+1:]

            s_smp, s_aux, s_stat = sampler._get_sample(smp[s_id], s_aux)
            smp[s_id] = s_smp
            if "prev_sample" in s_aux:
                smp[s_id-1] = s_aux["prev_sample"]
                del s_aux["prev_sample"]
            for av_label, av in s_aux.items():
                aux["block_"+str(s_id)+"_"+av_label] = av
            for st_label, st in s_stat.items():
                stat["block_"+str(s_id)+"_"+st_label] = st

        smp = np.concatenate(smp)

        return smp, aux, stat

    def _adapt(self, n, smp, aux, stat):
        smp = [smp[dims] for dims in self.blocks]

        for s_id, sampler in enumerate(self.samplers):
            s_aux = {'_'.join(av_label.split('_')[2:]): av
                     for av_label, av in aux.items()
                     if "block_"+str(s_id) in av_label}
            s_stat = {'_'.join(st_label.split('_')[2:]): st
                      for st_label, st in stat.items()
                      if "block_"+str(s_id) in st_label}
            s_aux["logpdf_args"] = smp[:s_id] + smp[s_id+1:]

            s_smp, s_aux, s_stat = sampler._adapt(n, smp[s_id], s_aux, s_stat)
            smp[s_id] = s_smp
            for av_label, av in s_aux.items():
                aux["block_"+str(s_id)+"_"+av_label] = av
            for st_label, st in s_stat.items():
                stat["block_"+str(s_id)+"_"+st_label] = st

        smp = np.concatenate(smp)

        return smp, aux, stat
