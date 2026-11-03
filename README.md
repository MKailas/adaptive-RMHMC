# Adaptive Riemannian Manifold HMC

This repository contains a JAX implementation of Hamiltonian Monte Carlo (HMC)
and the No-U-Turn Sampler (NUTS) with adaptive position-dependent mass matrices,
as described in:

> [M. Kailas, M. Vihola, J. Wallin: Adaptive
Riemannian Manifold Hamiltonian Monte Carlo with Hierarchical Metric.
ArXiv:2604.09832](https://arxiv.org/abs/2604.09832)

## Notes on the code

Standard HMC uses a fixed, position-independent mass matrix (metric) to
precondition the Hamiltonian dynamics. In this code this is extended in two
directions: position-dependent mass matrices and online adaptation.

**Position-dependent mass matrices.** For hierarchical models, posterior
geometry often varies with position in a way that a fixed metric cannot
capture. The `BaseRMHMC` class implements a symmetric splitting integrator for
Hamiltonians with a position-dependent kinetic energy, partitioning parameters
into blocks whose metric may depend on other (conditioning) coordinates. The
augmented log-density includes the corresponding log-determinant correction.

**Online adaptation.** The metric and step size are tuned during sampling using
stochastic approximation. Several adaptation strategies are provided and (for
mass matrices) can be selected per coordinate block:

- *Step size*: Nesterov dual averaging (`NDAAdaptationMixin`) or Robbins–Monro
  with sign-change-based effective sample count (`AdaptiveRMAdaptationMixin`).
- *Covariance-based mass matrix*: empirical covariance, full-rank or diagonal
  (`FullRankMassAdaptationMixin`, `DiagonalMassAdaptationMixin`).
- *Hessian-based mass matrix*: gradient outer-product estimator, full-rank or
  diagonal (`FullRankHessianAdaptationMixin`, `DiagonalHessianAdaptationMixin`).
- *Log-linear position-dependent mass*: the log-mass for each coordinate is
  modelled as an affine function of the conditioning coordinates, adapted online
  (`LogLinearHessianAdaptationMixin`, `SparseLogLinearHessianAdaptationMixin`).

**Mixin composition.** Samplers are assembled by combining a base sampler with
adaptation mixins via multiple inheritance. For example:

```python
class AdaptiveRMNUTS(
    GeneralizedUTurnMixin,
    RMNUTS,
    AdaptiveRMAdaptationMixin,
    LogLinearHessianAdaptationMixin,
    DiagonalHessianAdaptationMixin
):
    pass
```

Care needs to be taken with the order of the mixin classes to get the desired
behavior. In the example above, `GeneralizedUTurnMixin` needs to be *before*
`RMNUTS` (which implements the Euclidean U-Turn condition), as otherwise
Python's Method Resolution Order implies that the Euclidean U-Turn condition
from `RMNUTS` will be used.

Finally, note that the NUTS implementation is not written with efficiency in
mind. Instead, it is possible to save all the integration trajectories during
sampling by passing `full_statistics=True` and `"path" in save_aux`.

## Dependencies

```
jax
numpy
scipy
arviz
```

In addition, the example notebooks use `matplotlib`, `seaborn` and `pandas`.

## Examples and article reproduction

Jupyter notebooks illustrate the use of the library on realistic models and
permit the reproduction of figures and numbers in the paper. For the 
reproduction of the replications reported in the paper, the standalone Python
scripts in the root folder need to be run before the `replication` notebooks
may be run.
