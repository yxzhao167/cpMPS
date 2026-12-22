"""MPO builders against dense generators assembled from the model rules."""
import numpy as np

from cpmps.models import Model, shift, density_mpo
from cpmps.reference import dense_mpo, dense_generator, principal_states


def check(model, s):
    operator = dense_mpo(model.mpo(s))
    reference = dense_generator(model, s)
    assert operator.shape == (2**model.n, 2**model.n)
    assert np.max(abs(operator - reference)) < 2e-13, (model, s)
    assert np.max(abs(operator - operator.T)) < 2e-13


def test_kcm_against_dense_rules():
    for name in ("fa", "east"):
        for c in (0.5, 0.3):
            for model in (Model(name, 2, 2, c), Model(name, 3, 2, c), Model(name, 2, 3, c)):
                for s in (0.0, 0.001, 0.12, 1.0):
                    check(model, s)


def test_ssep_against_dense_rules():
    for model in (Model("ssep", 2, 2), Model("ssep", 3, 2), Model("ssep", 2, 3)):
        for s in (0.0, 0.12, 1.0):
            check(model, s)
        untilted = dense_mpo(model.mpo(0.0))
        assert np.max(abs(untilted.sum(axis=0))) < 2e-13  # column sums vanish
        assert abs(principal_states(untilted)[0][0]) < 1e-12  # uniform stationary state


def test_jump_part_and_shift():
    model = Model("fa", 3, 2)
    full, jumps = dense_mpo(model.mpo(0.2)), dense_mpo(model.mpo(0.2, jumps_only=True))
    diagonal = full - jumps
    assert np.max(abs(diagonal - np.diag(np.diag(diagonal)))) < 1e-14  # escape rates only
    assert np.all(np.diag(diagonal) <= 0)
    moved = dense_mpo(shift(model.mpo(0.2), 0.3))
    assert np.max(abs(moved - (full - 0.3 * np.eye(len(full))))) < 1e-13


def test_geometry_and_validation():
    model = Model("fa", 4, 2)
    assert model.n == 15 and model.volume == 16 and model.pinned
    assert len(model.edges) == 2 * 4 * 3 and model.edges[:2] == ((-1, 3), (-1, 0))
    cube = Model("ssep", 3, 3)
    assert cube.n == 27 and not cube.pinned
    assert sorted(set(cube.reservoirs.ravel().tolist())) == [0, 1, 2, 3]
    assert np.array_equal(Model("ssep", 3, 2).reservoirs.ravel()[[0, 1, 3]], [1, 1, 1])
    for bad in (
        dict(name="fa", L=2, dim=1),
        dict(name="ssep", L=2, dim=2, c=0.3),
        dict(name="fa", L=2, dim=2, c=1.0),
        dict(name="ising", L=2, dim=2),
    ):
        try:
            Model(**bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    assert Model("fa", 4, 2).describe() == dict(
        name="fa", L=4, dim=2, c=0.5, sites=15, physics="FA-additive"
    )


def test_density_mpo():
    model = Model("ssep", 3, 2)
    from math import exp

    magnetization = sum((1 - 2 * bin(x).count("1") / 9) for x in range(2**9)) / 2**9
    assert abs(magnetization) < 1e-15
    square = dense_mpo(density_mpo(9, squared_magnetization=True))
    expected = np.array([(1 - 2 * bin(x).count("1") / 9) ** 2 for x in range(2**9)])
    assert np.max(abs(np.diag(square) - expected)) < 1e-14
    assert np.max(abs(square - np.diag(np.diag(square)))) < 1e-14
