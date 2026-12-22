"""Independent dense reference implementations, used to validate the MPO builders.

The generators here are assembled straight from the flip or hop rules of each model,
without any matrix product structure.  They only serve the test suite and small-system
checks.
"""
from math import exp, sqrt

import numpy as np

from .models import Model


def dense_mpo(operators):
    """Contract an MPO to a dense matrix. Chain site 0 is the least significant bit."""
    env = {0: np.ones((1, 1))}
    for _, _, terms in operators:
        nxt = {}
        for i, j, op in terms:
            if i in env:
                nxt[j] = nxt.get(j, 0) + np.kron(op, env[i])
        env = nxt
    return env[0]


def _chain_index(model, coordinate):
    """Chain index of a lattice coordinate; the pinned origin has index -1."""
    return model.coordinates.index(tuple(coordinate)) - int(model.pinned)


def kcm_generator(model, s):
    """Dense tilted generator of the FA or East model on an open lattice."""
    n, q = model.n, exp(-s)
    amplitude = q * sqrt(model.c * (1 - model.c))
    signs = (1, -1) if model.name == "fa" else (-1,)
    generator = np.zeros((2**n, 2**n))
    for state in range(2**n):
        for site in range(n):
            coord = list(model.coordinates[site + int(model.pinned)])
            occupied_neighbours = 0
            for axis in range(model.dim):
                for sign in signs:
                    other = coord.copy()
                    other[axis] += sign
                    if all(0 <= x < model.L for x in other):
                        j = _chain_index(model, other)
                        occupied_neighbours += 1 if j == -1 else (state >> j) & 1
            if not occupied_neighbours:
                continue
            if (state >> site) & 1:
                generator[state, state] -= occupied_neighbours * (1 - model.c)
            else:
                generator[state, state] -= occupied_neighbours * model.c
            generator[state ^ (1 << site), state] += amplitude * occupied_neighbours
    return generator


def ssep_generator(model, s):
    """Dense tilted generator of the open symmetric exclusion process."""
    n, q = model.n, exp(-s)
    generator = np.zeros((2**n, 2**n))
    for state in range(2**n):
        for site, channels in enumerate(model.reservoirs[int(model.pinned) :]):
            if channels:
                generator[state, state] -= 0.5 * channels
                generator[state ^ (1 << site), state] += 0.5 * channels * q
        for i, j in model.edges:
            if ((state >> i) ^ (state >> j)) & 1:
                generator[state, state] -= 1.0
                generator[state ^ (1 << i) ^ (1 << j), state] += q
    return generator


def dense_generator(model, s):
    """Dense tilted generator of ``model`` at bias ``s``."""
    if model.name == "ssep":
        return ssep_generator(model, s)
    return kcm_generator(model, s)


def principal_states(generator, k=2):
    """The ``k`` largest eigenvalues of a dense symmetric matrix and their eigenvectors."""
    values, vectors = np.linalg.eigh(generator)
    return values[::-1][:k].copy(), vectors[:, ::-1][:, :k].copy()


def small_models():
    """Models small enough for dense reference calculations."""
    return [
        Model("fa", 2, 2),
        Model("fa", 3, 2),
        Model("fa", 2, 3),
        Model("east", 2, 2),
        Model("east", 3, 2),
        Model("east", 2, 3),
        Model("ssep", 2, 2),
        Model("ssep", 3, 2),
        Model("ssep", 2, 3),
    ]
