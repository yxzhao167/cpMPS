"""cpMPS sweeps against dense diagonalization on small lattices."""
import numpy as np
from cpmps.contractions import array
import pytest
import torch

from cpmps import (
    FieldOperators,
    Model,
    combine,
    device,
    gram,
    measure,
    project,
    select,
    sweep,
    seed,
)
from cpmps.contractions import tensor
from cpmps.mps import wavefunction
from cpmps.states import product
from cpmps.reference import dense_generator, principal_states

CASES = [
    Model("fa", 2, 2),
    Model("fa", 3, 2),
    Model("east", 3, 2),
    Model("fa", 2, 3),
    Model("east", 2, 3),
    Model("ssep", 2, 2),
    Model("ssep", 3, 2),
    Model("ssep", 2, 3),
]

DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
    ),
]


def dense_observables(model, s):
    generator = dense_generator(model, s)
    values, vectors = principal_states(generator)
    bits = np.arange(2**model.n)
    occupied = np.array([bin(x).count("1") for x in bits])
    low = np.array([np.sum(vectors[occupied <= 4, k] ** 2) for k in range(2)])
    escape = np.diag(generator)  # = -K(x)
    activity = np.array([-np.sum(vectors[:, k] ** 2 * escape) / model.volume for k in range(2)])
    return values, vectors, low, activity + values / model.volume


@pytest.mark.parametrize("name", DEVICES)
@pytest.mark.parametrize("model", CASES, ids=lambda m: f"{m.name}{m.dim}d_L{m.L}")
@pytest.mark.parametrize("s", [0.02, 0.7])
def test_sweep_reaches_the_two_principal_states(model, s, name):
    dev = device(name)
    ops = FieldOperators(model.mpo(s), dev, jumps=model.mpo(s, jumps_only=True))
    frame = seed(model, dev)
    bond = 32 if model.n <= 8 else 48
    for trip in range(6):
        frame, residual = sweep(frame, ops.sweep, bond)
    row, C, _ = measure(frame, ops, model.volume)
    values, vectors, low, activity = dense_observables(model, s)
    assert np.max(abs(np.array(row["theta"]) - values)) < 2e-9, row["theta"]
    assert np.max(abs(np.array(row["low"]) - low)) < 2e-8
    assert np.max(abs(np.array(row["activity_per_site"]) - activity)) < 2e-8
    assert max(row["residual"]) < 2e-6
    assert row["rank"] == 2
    assert np.max(abs(gram(frame) - np.eye(2))) < 1e-10
    psi = array(wavefunction(frame, tensor(C, dev)))
    # Exact levels that are degenerate to the Ritz value are interchangeable.
    for k in range(2):
        near = np.flatnonzero(abs(values - row["theta"][k]) < 1e-6)
        fidelity = np.sum((vectors[:, near].T @ psi[:, k]) ** 2)
        assert fidelity > 1 - 2e-8, (k, fidelity)
    assert max(residual, 0.0) < 2e-8


def test_random_start_and_sweep_on_cpu():
    from cpmps import initial

    model = Model("fa", 3, 2)
    dev = device("cpu")
    ops = FieldOperators(model.mpo(0.1), dev)
    frame = initial(model.n, 16, 7, dev)
    assert (
        frame[0].shape[:2] == (2, 2) and 2 <= frame[0].shape[2] <= 16 and frame[-1].shape[-1] == 1
    )
    again = initial(model.n, 16, 7, dev)
    import torch

    assert all(torch.allclose(a, b) for a, b in zip(frame, again))
    frame, _ = sweep(frame, ops.sweep, 16)
    row, _, _ = measure(frame, ops, model.volume)
    values, _, _, _ = dense_observables(model, 0.1)
    assert abs(row["theta"][0] - values[0]) < 1e-7


def test_select_and_project_keep_the_leading_pair():
    model = Model("ssep", 3, 2)
    dev = device("cpu")
    s = 0.3
    ops = FieldOperators(model.mpo(s), dev)
    frame = seed(model, dev)
    extra = product([[0.0, 1.0]] * model.n, dev)  # the pure occupied phase
    joined = combine(frame, extra)
    assert joined[0].shape[0] == 3
    C, energies = select(joined, ops)
    assert C.shape == (3, 2) and energies[0] <= energies[1]
    # The selection is variational inside the enlarged span: its Ritz value is the best
    # available there and can only be worse than the exact principal value.
    S3, H3 = gram(joined), gram(joined, ops.shifted, channels=ops.linear)
    from scipy.linalg import eigh

    best = eigh(H3, S3)[0][-1] - ops.shift
    assert abs(best - (-energies[0])) < 1e-9
    reduced = project(joined, C, dev)
    assert reduced[0].shape[0] == 2
    assert np.max(abs(gram(reduced) - np.eye(2))) < 1e-10
    values, _, _, _ = dense_observables(model, s)
    assert -energies[0] <= values[0] + 1e-12  # theta is largest for the exact state


def test_field_operator_reuse_matches_direct_contraction():
    model = Model("east", 3, 3)
    dev = device("cpu")
    s, shift = 0.05, -0.4
    ops = FieldOperators(model.mpo(s), dev, shift=shift, jumps=model.mpo(s, jumps_only=True))
    frame = seed(model, dev)
    frame, _ = sweep(frame, ops.sweep, 24)
    S, H, HH = ops.moments(frame)
    direct = (gram(frame), gram(frame, ops.shifted), gram(frame, ops.shifted, True))
    assert max(np.max(abs(a - b)) for a, b in zip((S, H, HH), direct)) < 1e-12
    assert np.max(abs(ops.jump_moment(frame) - gram(frame, ops.jumps_mpo))) < 1e-12
