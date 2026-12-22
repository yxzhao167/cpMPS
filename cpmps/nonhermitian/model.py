"""Tilted generator of the two- and three-dimensional asymmetric simple exclusion process.

Particles hop on an open ``L x L`` lattice with rate ``px`` to the right and ``1 - px`` to
the left along x, and ``py`` / ``1 - py`` downwards along y.  Boundaries are coupled to
reservoirs, or closed periodically, or reflecting.  The biases ``x`` and ``y`` weight every
hop and every boundary event by ``exp(+-bias)``; the largest eigenvalue of the resulting
non-symmetric matrix is the scaled cumulant generating function.  Supplying pz adds a third axis. Transverse reservoir
currents follow the opposite sign convention to the corresponding bulk hops.
"""
from dataclasses import dataclass, asdict

import numpy as np

from ..reference import dense_mpo

IDENTITY = np.eye(2)
EMPTY = np.zeros((2, 2))
NUMBER = np.diag([0.0, 1.0])
SP = np.array([[0.0, 0.0], [1.0, 0.0]])
SM = SP.T
CLOSING = (SM, SP, NUMBER)
BOUNDARIES = ("open", "periodic", "reflect")


@dataclass(frozen=True)
class Case:
    """Rates and boundary condition of one process."""

    bc: str = "open"
    px: float = 0.9
    py: float = 0.9
    bx: float = 0.5
    by: float = 0.5

    pz: float | None = None
    bz: float = 0.5

    def __post_init__(self):
        if self.bc not in BOUNDARIES:
            raise ValueError("bc must be open, periodic or reflect")

        rates = [self.px, self.py, self.bx, self.by, self.bz]
        if self.pz is not None:
            rates.append(self.pz)
        if not all(0 <= p <= 1 for p in rates):
            raise ValueError("rates must lie in [0, 1]")

    @property
    def dim(self):
        return 2 if self.pz is None else 3

    def describe(self):
        data = asdict(self)
        if self.dim == 2:
            del data["pz"], data["bz"]
        return dict(data, physics=f"ASEP-{self.dim}D-tilted-generator")


def _events(case, L, x, y, z):
    """Positive bulk hops and signed reservoir events, with x fastest."""
    if L < 2:
        raise ValueError("the lattice needs at least two sites per axis")
    if (z is None) != (case.dim == 2):
        raise ValueError("provide pz and z together for a cubic lattice")
    axes = [("x", 1, case.px, case.bx, x), ("y", L, case.py, case.by, y)]
    if case.dim == 3:
        axes.append(("z", L * L, case.pz, case.bz, z))
    for i in range(L**case.dim):
        for axis, stride, p, b, bias in axes:
            coord = i // stride % L
            if coord < L - 1:
                yield i, i + stride, p, 1 - p, bias, axis
            elif case.bc == "periodic":
                yield i, i - (L - 1) * stride, p, 1 - p, bias, axis
            if case.bc == "open":
                # Transverse reservoir currents have the opposite orientation
                # to bulk hops in the reference implementation.
                first = (-1, i) if axis == "x" else (i, -1)
                if coord == 0:
                    yield first[0], first[1], b, 1 - b, bias, axis
                if coord == L - 1:
                    yield first[1], first[0], b, 1 - b, bias, axis


def events(case, L, x, y, *, z=None):
    """Yield source, target, forward/backward rates, bias and x-axis flag.

    Reservoirs have index -1. Forward and reverse rates are multiplied by
    exp(bias) and exp(-bias) respectively, except on the diagonal.
    """
    for i, j, p, q, b, axis in _events(case, L, x, y, z):
        yield i, j, p, q, b, axis == "x"


def mpo(case, L, x, y, current=None, *, z=None):
    """Tilted generator, or its derivative along the selected current axis."""
    if current is not None and current not in tuple("xyz"[: case.dim]):
        raise ValueError("invalid current axis")
    n = L**case.dim
    site = [EMPTY.copy() for _ in range(n)]
    beginnings = [{} for _ in range(n)]
    for i, j, p, q, b, axis in _events(case, L, x, y, z):
        if current is not None and axis != current:
            continue
        forward = p * np.exp(b)
        backward = q * np.exp(-b) * (-1 if current else 1)
        if min(i, j) < 0:
            t = max(i, j)
            if i < 0:  # reservoir -> site is the forward direction
                site[t] += forward * SP + backward * SM
                if current is None:
                    site[t] -= p * (IDENTITY - NUMBER) + q * NUMBER
            else:  # site -> reservoir is the forward direction
                site[t] += forward * SM + backward * SP
                if current is None:
                    site[t] -= p * NUMBER + q * (IDENTITY - NUMBER)
        else:
            a, c = min(i, j), max(i, j)
            # Channel 0 creates at ``a`` and annihilates at ``c``, channel 1 the reverse.
            terms = (
                [(0, backward * SP), (1, forward * SM)]
                if i < j
                else [(0, forward * SP), (1, backward * SM)]
            )
            if current is None:
                site[i] -= p * NUMBER
                site[j] -= q * NUMBER
                terms.append((2, (p + q) * NUMBER))
            for kind, value in terms:
                key = (c, kind)
                beginnings[a][key] = beginnings[a].get(key, 0) + value
    operators, previous = [], ["start"]
    for i in range(n):
        active = sorted(
            {k for k in [*previous, *beginnings[i]] if isinstance(k, tuple) and k[0] > i}
        )
        following = ["end"] if i == n - 1 else ["start", "end", *active]
        entries = []

        def put(source, target, operator):
            if source in previous and target in following and np.any(operator):
                entries.append((previous.index(source), following.index(target), operator))

        put("start", "start", IDENTITY)
        put("end", "end", IDENTITY)
        put("start", "end", site[i])
        for key, value in beginnings[i].items():
            put("start", key, value)
        for key in previous:
            if isinstance(key, tuple):
                if key[0] == i:
                    put(key, "end", CLOSING[key[1]])
                else:
                    put(key, key, IDENTITY)
        operators.append((len(previous), len(following), entries))
        previous = following
    return operators


def transpose(operators):
    """MPO of the transposed generator, used for the left eigenstate."""
    return [(a, b, [(i, j, v.T) for i, j, v in terms]) for a, b, terms in operators]


def ed_generator(case, L, x, y, *, z=None):
    """Dense tilted generator assembled from single events, without matrix products.

    Periodic boundaries are restricted to the half-filled sector, where the principal
    state lives.  Returns the list of basis states and the matrix on that sector; bit
    ``j`` of a basis state is the occupation of chain site ``j``, the convention of
    :func:`cpmps.reference.dense_mpo`.
    """
    if L < 2:
        raise ValueError("the lattice needs at least two sites per axis")
    nsites = L**case.dim
    if nsites > 12:
        raise ValueError("dense reference limited to 12 sites")
    states = [
        i for i in range(1 << nsites) if case.bc != "periodic" or i.bit_count() == nsites // 2
    ]
    index = {s: k for k, s in enumerate(states)}
    generator = np.zeros((len(states), len(states)))

    def mask(site):
        return 0 if site == -1 else 1 << site

    for i, j, p, q, b, _ in events(case, L, x, y, z=z):
        for source, target, rate, field in ((i, j, p, b), (j, i, q, -b)):
            m, n = mask(source), mask(target)
            for k, s in enumerate(states):
                if (m and not s & m) or (n and s & n):
                    continue
                generator[index[s ^ m ^ n], k] += rate * np.exp(field)
                generator[k, k] -= rate
    return states, generator
