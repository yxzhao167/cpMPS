"""Lattice models and their matrix product operators.

Conventions
-----------
* Sites are ordered lexicographically with the last axis fastest.  For East and higher-dimensional FA the site at
  the origin is pinned in the occupied state and removed from the chain, so a lattice of
  linear size ``L`` in ``dim`` dimensions has ``L**dim - 1`` free sites.
* ``s`` is the activity bias.  Every allowed jump carries the factor ``exp(-s)``; the
  diagonal keeps the untilted escape rates.  The returned operator is the symmetric
  (similar) version of the tilted generator, whose largest eigenvalue is the scaled
  cumulant generating function ``theta(s)``.
* ``fa``    additive Fredrickson-Andersen model: a flip needs occupied neighbours, the rate
            is the sum of the facilitations.
* ``east``  directed East model: a flip needs an occupied predecessor (left, up, back).
* ``ssep``  symmetric simple exclusion process on an open lattice coupled to reservoirs.
            In one dimension each end has one channel. In two dimensions every boundary site has one reservoir channel; in three
            dimensions every exterior face carries one channel.
"""
from dataclasses import dataclass, asdict
from functools import cached_property
from itertools import product
from math import exp, sqrt

import numpy as np

IDENTITY = np.eye(2)
OCCUPIED = np.diag([0.0, 1.0])
Z = np.diag([1.0, -1.0])
UP = np.array([[0.0, 0.0], [1.0, 0.0]])
DOWN = UP.T
FLIP = UP + DOWN

NAMES = ("fa", "east", "ssep")


@dataclass(frozen=True)
class Model:
    """One model on an open chain, square or cube of linear size ``L``."""

    name: str
    L: int
    dim: int
    c: float = 0.5

    def __post_init__(self):
        if self.name not in NAMES:
            raise ValueError("model must be fa, east or ssep")
        if self.L < 2 or self.dim not in (1, 2, 3):
            raise ValueError("use dimension 1, 2 or 3 with L >= 2")
        if self.dim == 1 and self.L < 3:
            raise ValueError("chain scans require L >= 3")
        if not 0 < self.c < 1 or (self.name == "ssep" and self.c != 0.5):
            raise ValueError("KCM requires 0 < c < 1; SSEP has density 1/2")

    @property
    def volume(self):
        """Number of lattice sites, the pinned one included."""
        return self.L**self.dim

    @property
    def pinned(self):
        """Whether the origin is pinned occupied and left out of the chain."""
        return self.name == "east" or (self.name == "fa" and self.dim > 1)

    @property
    def exclude_empty(self):
        """The open FA chain has an isolated vacuum outside the physical sector."""
        return self.name == "fa" and self.dim == 1

    @property
    def n(self):
        """Number of sites in the matrix product chain."""
        return self.volume - int(self.pinned)

    @cached_property
    def coordinates(self):
        return tuple(product(range(self.L), repeat=self.dim))

    @cached_property
    def edges(self):
        """Positive-axis bonds in chain indices. A pinned endpoint has index -1."""
        bonds = []
        for j, coord in enumerate(self.coordinates):
            for axis, x in enumerate(coord):
                if x + 1 < self.L:
                    stride = self.L ** (self.dim - axis - 1)
                    bonds.append((j - int(self.pinned), j + stride - int(self.pinned)))
        return tuple(bonds)

    @cached_property
    def reservoirs(self):
        """Number of reservoir channels of every site (zero in the bulk)."""
        faces = np.array(
            [sum(x == 0 or x == self.L - 1 for x in site) for site in self.coordinates]
        )
        return (faces > 0).astype(int) if self.dim == 2 else faces

    def mpo(self, s, jumps_only=False):
        """MPO of the tilted generator ``H_s``, or of its weighted jump part.

        The MPO is a list with one entry per chain site.  Each entry is
        ``(left_bond, right_bond, terms)`` with ``terms`` a list of
        ``(left_channel, right_channel, 2x2 operator)``.  With ``jumps_only`` the diagonal
        escape terms are dropped, which leaves ``exp(-s) T``: every jump carries its
        statistical weight.  The leading state expectation of ``exp(-s) T``
        is the dynamical activity, i.e. ``-d theta / d s``.
        """
        q = exp(-s)
        if self.name == "ssep":
            closing = (DOWN, UP, Z)
            pairs = [(q * UP, 0), (q * DOWN, 1)]
            if not jumps_only:
                pairs.append((0.5 * Z, 2))
            onsite = [
                0.5 * m * (q * FLIP if jumps_only else q * FLIP - IDENTITY) for m in self.reservoirs
            ]
        else:
            flip = q * sqrt(self.c * (1 - self.c)) * FLIP
            if not jumps_only:
                flip = flip - np.diag([self.c, 1 - self.c])
            closing = (flip, OCCUPIED)
            pairs = [(OCCUPIED, 0)]
            if self.name == "fa":
                pairs.append((flip, 1))
            onsite = [np.zeros((2, 2)) for _ in range(self.n)]

        opening = [[] for _ in range(self.n)]
        cuts = [set() for _ in range(self.n + 1)]
        for i, j in self.edges:
            if i == -1:
                onsite[j] += flip  # occupied corner facilitates j and never flips
                continue
            if self.name == "ssep" and not jumps_only:
                onsite[i] = onsite[i] - 0.5 * IDENTITY
            for op, kind in pairs:
                tag = (j, kind)
                opening[i].append((tag, op))
                for cut in range(i + 1, j + 1):
                    cuts[cut].add(tag)

        # start=0 and done=1 on every internal cut. The two edge bonds are scalar.
        bond_labels = (
            [["start"]] + [["start", "done", *sorted(cut)] for cut in cuts[1:-1]] + [["done"]]
        )
        operators = []
        for i in range(self.n):
            left, right = bond_labels[i : i + 2]
            li = {ch: k for k, ch in enumerate(left)}
            ri = {ch: k for k, ch in enumerate(right)}
            terms = [(li[ch], ri[ch], IDENTITY) for ch in left if ch in ri]
            for tag in left:
                if isinstance(tag, tuple) and tag[0] == i:
                    terms.append((li[tag], ri["done"], closing[tag[1]]))
            for tag, op in opening[i]:
                terms.append((li["start"], ri[tag], op))
            if np.any(onsite[i]):
                terms.append((li["start"], ri["done"], onsite[i]))
            operators.append((len(left), len(right), terms))
        return operators

    def optimization_mpo(self, s):
        """Lower the isolated FA vacuum during sweeps. Measurements use mpo(s)."""
        operators = self.mpo(s)
        if not self.exclude_empty:
            return operators
        empty = IDENTITY - OCCUPIED
        result = []
        for i, (a, b, terms) in enumerate(operators):
            left = a if i else 0
            right = b if i < self.n - 1 else 0
            value = -4 * empty if i == 0 else empty
            result.append((a + int(i > 0), b + int(i < self.n - 1), [*terms, (left, right, value)]))
        return result

    def describe(self):
        """Plain-dict description used in checkpoint metadata."""
        return dict(
            asdict(self), sites=self.n, physics="FA-additive" if self.name == "fa" else self.name
        )


def shift(mpo, offset):
    """Return a copy of ``mpo`` with ``-offset * identity`` added on its first site."""
    first = list(mpo[0])
    a, b, terms = first
    done = 0 if len(mpo) == 1 else 1
    return [(a, b, terms + [(0, done, -offset * np.eye(2))])] + list(mpo[1:])


def density_mpo(n, squared_magnetization=False):
    """Mean occupation, or (sum Z / n)^2 including the diagonal self terms."""
    if squared_magnetization:
        terms = [
            (0, 0, IDENTITY),
            (1, 1, IDENTITY),
            (2, 2, IDENTITY),
            (0, 1, Z),
            (1, 2, 2 * Z / n**2),
            (0, 2, IDENTITY / n**2),
        ]
        end = 2
    else:
        terms = [(0, 0, IDENTITY), (1, 1, IDENTITY), (0, 1, OCCUPIED / n)]
        end = 1
    result = []
    for i in range(n):
        left = [0] if i == 0 else list(range(end + 1))
        right = [end] if i == n - 1 else list(range(end + 1))
        result.append(
            (
                len(left),
                len(right),
                [
                    (left.index(a), right.index(b), op)
                    for a, b, op in terms
                    if a in left and b in right
                ],
            )
        )
    return result
