""" base.py

Base class for models.
"""

import logging


import numpy as np


class BaseModel:
    def __init__(self, dimension):
        self.dimension = dimension

    def get_logpdf(self):
        raise NotImplementedError

    def normalize(self):
        raise NotImplementedError

    def transform(self):
        raise NotImplementedError

    def sample(self, N):
        x = np.random.randn(N, self.dimension)

        return self.transform(x)
