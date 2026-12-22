"""Competing directions that keep the other phase inside the coupler space.

A coupler inherited from a neighbouring bias can lose one phase near a dynamical
transition: both targets end up in the same phase and the scan follows the wrong branch.
At every field the scan therefore adds one or more candidate directions to the inherited
coupler and lets the original generator choose the two leading states.

* For the constrained models the candidate is the leading state of the generator restricted
  to a small set of legal configurations of low escape, built outward from the empty
  configuration.  The restriction uses a physical prior, the low-activity structure near
  the pinned corner, instead of a random direction.
* For the exclusion process the candidates are the best product state and its
  particle-hole partner.
"""
from functools import lru_cache
from math import exp, sqrt

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize

from .contractions import tensor


class KCM:
    """Configuration-space rules of a kinetically constrained model on an open lattice.

    A state is an integer whose bit ``j`` is the occupation of chain site ``j``.  A site
    flips when at least one of its facilitating neighbours is occupied: every neighbour
    for the FA model, the predecessors only for the East model.  The pinned corner counts
    as occupied.
    """

    def __init__(self, model, s):
        L, dim = model.L, model.dim
        self.model, self.s, self.n = model, s, model.n
        self.c = model.c
        self.amplitude = exp(-s) * sqrt(model.c * (1 - model.c))
        signs = (-1,) if model.name == "east" else (-1, 1)
        self.fixed, self.adjacent, self.transpose = [], [], []
        for site in range(model.n):
            coord = model.coordinates[site + int(model.pinned)]
            neighbours, mirror = [], list(coord)
            for axis in range(dim):
                for sign in signs:
                    other = list(coord)
                    other[axis] += sign
                    if all(0 <= x < L for x in other):
                        neighbours.append(model.coordinates.index(tuple(other)) - int(model.pinned))
            if model.exclude_empty:
                mirror[0] = L - 1 - mirror[0]
            elif dim > 1:
                mirror[-2], mirror[-1] = mirror[-1], mirror[-2]
            self.fixed.append(int(-1 in neighbours))
            self.adjacent.append(sum(1 << j for j in neighbours if j != -1))
            self.transpose.append(model.coordinates.index(tuple(mirror)) - int(model.pinned))

    @lru_cache(maxsize=8192)
    def flips(self, state):
        """Legal flips of ``state`` as ``(site, target, facilitation)``."""
        return tuple(
            (j, state ^ (1 << j), fixed + (mask & state).bit_count())
            for j, (fixed, mask) in enumerate(zip(self.fixed, self.adjacent))
            if fixed + (mask & state).bit_count()
        )

    def escape(self, state):
        """Total facilitation: the number of directed flippable pairs."""
        return sum(
            fixed + (mask & state).bit_count() for mask, fixed in zip(self.adjacent, self.fixed)
        )

    def mirror(self, state):
        """Reflection that exchanges the last two lattice axes."""
        return sum(1 << self.transpose[j] for j in range(self.n) if (state >> j) & 1)

    def action(self, vec):
        """Apply the symmetric tilted generator to a sparse state ``{configuration: amplitude}``.

        Entries are produced for every reached configuration, including those outside the
        support of ``vec``.
        """
        out = {}
        for state, a in vec.items():
            diagonal = 0.0
            for site, dest, facilitation in self.flips(state):
                out[dest] = out.get(dest, 0.0) + self.amplitude * facilitation * a
                diagonal += facilitation * ((1 - self.c) if (state >> site) & 1 else self.c)
            out[state] = out.get(state, 0.0) - diagonal * a
        return out


def low_escape_state(model, s, cap=256):
    """Leading state of the generator restricted to low-escape legal configurations.

    Configurations are added in complete shells of legal flips outward from the empty
    one (both edge excitations for an open FA chain). At the budget boundary those of lower escape are preferred, and a reflection
    orbit is added as a whole so that the diagonal symmetry is not broken.  Returns the
    sparse state, the number of configurations per shell and the restricted Ritz value.
    """
    rules = KCM(model, s)
    # On an unpinned FA chain start with both endpoint excitations.
    seen = {1, 1 << (model.n - 1)} if model.exclude_empty else {0}
    if cap < len(seen):
        raise ValueError("candidate budget too small for the seed orbit")
    frontier, layers = set(seen), [len(seen)]
    while frontier and len(seen) < cap:
        following = {dest for x in frontier for _, dest, _ in rules.flips(x)} - seen
        if not following:
            break
        chosen = set()
        for state in sorted(following, key=lambda x: (rules.escape(x), min(x, rules.mirror(x)), x)):
            if state in chosen:
                continue
            orbit = {state, rules.mirror(state)}
            if not orbit <= following:
                raise ValueError("the reflection orbit leaves the shell")
            if len(seen) + len(chosen) + len(orbit) <= cap:
                chosen.update(orbit)
        if not chosen:
            break
        layers.append(len(chosen))
        seen.update(chosen)
        frontier = chosen
    states = sorted(seen)
    index = {x: i for i, x in enumerate(states)}
    generator = np.zeros((len(states), len(states)))
    for column, state in enumerate(states):
        diagonal = 0.0
        for site, dest, facilitation in rules.flips(state):
            diagonal += facilitation * ((1 - model.c) if (state >> site) & 1 else model.c)
            if dest in index:
                generator[index[dest], column] += rules.amplitude * facilitation
        generator[column, column] = -diagonal
    if not np.array_equal(generator, generator.T):
        raise ValueError("the restricted generator is not symmetric")
    values, vectors = eigh(generator, subset_by_index=[len(states) - 1, len(states) - 1])
    coefficients = vectors[:, -1]
    if sum(coefficients) < 0:
        coefficients = -coefficients
    return dict(zip(states, coefficients)), layers, float(values[-1])


def sparse_to_mps(vec, n):
    """Lossless matrix product state of a sparse state given on ``n`` sites.

    The distinct prefixes on the left and the distinct suffixes on the right are the
    bond indices; only the central tensor carries amplitudes.
    """
    states = list(vec)
    prefixes = [sorted({x % (1 << j) for x in states}) for j in range(n + 1)]
    suffixes = [sorted({x >> j for x in states}) for j in range(n + 1)]
    center = next(j for j in range(n) if len(prefixes[j + 1]) >= len(suffixes[j + 1]))
    frame = []
    for j in range(n):
        left = prefixes[j] if j <= center else suffixes[j]
        right = prefixes[j + 1] if j < center else suffixes[j + 1]
        site = np.zeros((len(left), 2, len(right)))
        li = {v: i for i, v in enumerate(left)}
        ri = {v: i for i, v in enumerate(right)}
        if j < center:
            for v, i in ri.items():
                site[li[v % (1 << j)], (v >> j) & 1, i] = 1.0
        elif j == center:
            for v, z in vec.items():
                site[li[v % (1 << j)], (v >> j) & 1, ri[v >> (j + 1)]] = z
        else:
            for v, i in li.items():
                site[i, v & 1, ri[v >> 1]] = 1.0
        frame.append(site)
    return frame


def sparse_stats(model, s, vec, nmax=4):
    """Norm, mean, variance and low-occupation weight of a sparse KCM state.

    The variance uses the full action of the generator, so it includes the weight that
    leaves the support.  The four numbers are an independent reference for the same
    quantities obtained from the matrix product representation.
    """
    rules = KCM(model, s)
    applied = rules.action(vec)
    mean = sum(a * applied[x] for x, a in vec.items())
    variance = sum((a - mean * vec.get(x, 0.0)) ** 2 for x, a in applied.items())
    return np.array(
        [
            sum(x * x for x in vec.values()),
            mean,
            variance,
            sum(a * a for x, a in vec.items() if x.bit_count() <= nmax),
        ]
    )


def product_candidates(model, s):
    """Best product state of the exclusion process and its particle-hole partner.

    The Rayleigh quotient is maximized over local real angles.  When the optimum is the
    uniform state, within ``1e-4`` of the symmetric angle, no candidate is needed.
    """
    n = model.n
    a, b = np.array(model.edges).T
    reservoirs = np.asarray(model.reservoirs, dtype=float)[int(model.pinned) :]
    q = exp(-s)

    def objective(t):
        sine, cosine = np.sin(t), np.cos(t)
        energy = 0.5 * (q * sine[a] * sine[b] + cosine[a] * cosine[b] - 1).sum() + 0.5 * np.dot(
            reservoirs, q * sine - 1
        )
        gradient = np.bincount(
            a, weights=0.5 * (q * cosine[a] * sine[b] - sine[a] * cosine[b]), minlength=n
        )
        gradient += np.bincount(
            b, weights=0.5 * (q * cosine[b] * sine[a] - sine[b] * cosine[a]), minlength=n
        )
        gradient += 0.5 * q * reservoirs * cosine
        return -energy, -gradient

    solution = minimize(
        objective,
        np.full(n, 0.32),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0, np.pi / 2)] * n,
        options={"ftol": 1e-15, "gtol": 1e-9, "maxiter": 250},
    )
    angles = solution.x
    if np.max(abs(angles - np.pi / 2)) < 1e-4:
        return []
    local = np.stack([np.cos(angles / 2), np.sin(angles / 2)], axis=1)
    return [[v.reshape(1, 2, 1) for v in x] for x in (local, local[:, ::-1])]


def candidates(model, s, device, cap=256, nmax=4):
    """Candidate frames and a record for one field."""
    if model.name == "ssep":
        return (
            [[tensor(site, device) for site in state] for state in product_candidates(model, s)],
            dict(kind="product", cap=cap),
        )
    vec, layers, energy = low_escape_state(model, s, cap)
    raw = sparse_to_mps(vec, model.n)
    record = dict(
        kind="low-escape",
        configurations=len(vec),
        shells=layers,
        restricted_theta=energy,
        max_bond=max(max(site.shape[0], site.shape[2]) for site in raw),
        cap=cap,
        reference=sparse_stats(model, s, vec, nmax).tolist(),
    )
    return [[tensor(site, device) for site in raw]], record
