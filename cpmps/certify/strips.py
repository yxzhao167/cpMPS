"""Interlaced row-strip decompositions of a two-dimensional lattice.

The rows are grouped in pairs in two different ways; every nearest-neighbour bond lies
inside a strip of at least one of the two layers.  Summing the two restricted operators
recovers the full operator.
"""
import numpy as np


def groups(L):
    return [
        [tuple(range(j, min(j + 2, L))) for j in range(0, L, 2)],
        [(0,)] + [tuple(range(j, min(j + 2, L))) for j in range(1, L, 2)],
    ]


def combos(es, lim):
    out = []

    def rec(inds, en):
        if len(inds) == len(es):
            out.append((en, inds))
            return
        arr = es[len(inds)]
        for i in range(np.searchsorted(arr, lim - en)):
            rec(inds + (i,), en + arr[i])

    rec((), 0.0)
    out.sort()
    return np.array([a for a, b in out]), np.array([b for a, b in out], dtype=np.int32)
