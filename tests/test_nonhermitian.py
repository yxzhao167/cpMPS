"""Non-symmetric generator and biorthogonal solver against dense diagonalization."""
import csv

import numpy as np
from cpmps.contractions import array
import pytest
import torch
from scipy.linalg import eig

from cpmps.contractions import device
from cpmps.mps import wavefunction
from cpmps.nonhermitian import (
    Case,
    Tilted,
    dense_mpo,
    ed_generator,
    events,
    initial,
    measure,
    mpo,
    one,
    residual,
    scan,
    step,
)
from cpmps.nonhermitian.solver import COLUMNS

DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
    ),
]
RATES = dict(px=0.83, py=0.31, bx=0.2, by=0.7)
BOUNDARIES = ["open", "periodic", "reflect"]


def dense_pair(case, L, x, y):
    """Largest eigenvalue and its left and right eigenvectors of the dense generator."""
    _, g = ed_generator(case, L, x, y)
    e, left, right = eig(g, left=True, right=True)
    i = int(np.argmax(e.real))
    return float(e[i].real), left[:, i], right[:, i]


@pytest.mark.parametrize("bc", BOUNDARIES)
def test_generator_matches_its_events(bc):
    case = Case(bc, **RATES)
    states, g = ed_generator(case, 3, 0.37, -0.42)
    concrete = dense_mpo(mpo(case, 3, 0.37, -0.42))
    np.testing.assert_allclose(concrete[np.ix_(states, states)], g, atol=2e-13)


@pytest.mark.parametrize("bc", BOUNDARIES)
def test_untilded_columns_sum_to_zero(bc):
    _, g = ed_generator(Case(bc, **RATES), 3, 0.0, 0.0)
    np.testing.assert_allclose(g.sum(axis=0), 0, atol=2e-13)


def test_reflecting_boundaries_are_a_similarity_transform():
    case = Case("reflect", **RATES)
    L, x, y = 3, 0.37, -0.42
    states, g = ed_generator(case, L, x, y)
    _, g0 = ed_generator(case, L, 0.0, 0.0)
    potential = np.array(
        [sum(x * (j % L) + y * (j // L) for j in range(L * L) if s >> j & 1) for s in states]
    )
    np.testing.assert_allclose(g, np.exp(potential[:, None] - potential) * g0, atol=2e-13)


def test_periodic_current_at_half_filling():
    case, L, h = Case("periodic", **RATES), 3, 1e-4
    n = L * L
    scgf = lambda a: float(np.linalg.eigvals(ed_generator(case, L, a, 0.0)[1]).real.max())
    expected = (2 * case.px - 1) * (n // 2) * (n - n // 2) / (n * (n - 1))
    np.testing.assert_allclose((scgf(h) - scgf(-h)) / (2 * h * n), expected, atol=1e-8)


@pytest.mark.parametrize("axis", ["x", "y"])
def test_currents_are_derivatives_of_the_generator(axis):
    case = Case("open", **RATES)
    L, x, y, h = 3, 0.37, -0.42, 1e-5
    plus = dense_mpo(mpo(case, L, x + h, y)) if axis == "x" else dense_mpo(mpo(case, L, x, y + h))
    minus = dense_mpo(mpo(case, L, x - h, y)) if axis == "x" else dense_mpo(mpo(case, L, x, y - h))
    np.testing.assert_allclose(
        dense_mpo(mpo(case, L, x, y, axis)), (plus - minus) / (2 * h), atol=2e-9
    )


def test_default_process_by_hand():
    """A few matrix elements written out from the definition of the process."""
    case = Case("open")
    x, y = 0.3, -0.2
    g = dense_mpo(mpo(case, 2, x, y))  # basis index: bit j is the occupation of site j
    assert case.px == 0.9 and case.bx == 0.5 and Case("open", 0.9, 0.9, 0.5, 0.5) == case
    enter = 0.5 * np.exp(x) + 0.5 * np.exp(-y)  # along x at column zero, along y at row zero
    leave = 0.5 * np.exp(x) + 0.5 * np.exp(
        -y
    )  # along x at the last column, along y at the last row
    assert g[2**0, 0] == pytest.approx(enter)
    assert g[0, 2**3] == pytest.approx(leave)
    assert g[2**3, 0] == pytest.approx(
        0.5 * np.exp(-x) + 0.5 * np.exp(y)
    )  # the reverse reservoir events
    assert g[0, 2**0] == pytest.approx(0.5 * np.exp(-x) + 0.5 * np.exp(y))
    assert g[2**1, 2**0] == pytest.approx(0.9 * np.exp(x))  # hop to the right
    assert g[2**0, 2**1] == pytest.approx(0.1 * np.exp(-x))  # hop to the left
    assert g[2**2, 2**0] == pytest.approx(0.9 * np.exp(y))  # hop downwards
    assert g[2**0, 2**2] == pytest.approx(0.1 * np.exp(-y))
    assert g[0, 0] == -4.0  # each empty site injects along x and along y
    assert sum(1 for _ in events(case, 2, x, y)) == 12


@pytest.mark.parametrize("name", DEVICES)
def test_solver_runs_and_matches_the_dense_pair(name):
    dev = device(name)
    case, L, x, y = Case("open", **RATES), 2, 0.05, -0.5
    field = Tilted(case, L, x, y, dev)
    right, left = initial(L * L, dev, 0), initial(L * L, dev, 1)
    for _ in range(2):
        right, left, max_local = step(field, right, left, 8, 1)
    row, v, u = measure(field, right, left)
    theta, l, r = dense_pair(case, L, x, y)
    assert abs(row["theta"] - theta) < 1e-9
    assert row["right_ritz"] == pytest.approx(row["left_ritz"], abs=1e-9)
    h = 1e-5
    for axis in ("x", "y"):
        plus = dense_pair(case, L, x + h, y)[0] if axis == "x" else dense_pair(case, L, x, y + h)[0]
        minus = (
            dense_pair(case, L, x - h, y)[0] if axis == "x" else dense_pair(case, L, x, y - h)[0]
        )
        assert abs(row[f"j_{axis}_site"] - (plus - minus) / (2 * h * L * L)) < 1e-8
    psi = array(wavefunction(v)[:, 0])
    phi = array(wavefunction(u)[:, 0])
    generator = dense_mpo(field.mpo)
    right_res = np.linalg.norm(generator @ psi - theta * psi) / np.linalg.norm(psi)
    left_res = np.linalg.norm(generator.T @ phi - theta * phi) / np.linalg.norm(phi)
    assert row["right_res"] == pytest.approx(right_res, abs=1e-7)
    assert row["left_res"] == pytest.approx(left_res, abs=1e-7)
    assert max(right_res, left_res) < 2e-6 and max_local < 2e-6
    overlap = lambda a, b: abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
    assert overlap(psi, r.real) > 1 - 1e-6 and overlap(phi, l.real) > 1 - 1e-6
    assert abs(row["overlap"] - overlap(phi, psi)) < 1e-12 and 0 < row["overlap"] <= 1


def test_single_target_frames_are_rejected_by_the_pair_solver():
    dev = device("cpu")
    case, L = Case("open"), 2
    field = Tilted(case, L, 0.2, -0.3, dev)
    frame = initial(L * L, dev)
    leading, value = one(frame, field.mpo, dev)
    assert leading[0].shape[0] == 1 and frame[0].shape[0] == 2
    assert residual(leading, field.mpo, value, dev) >= 0.0
    with pytest.raises(ValueError, match="two columns"):
        step(field, leading, frame, 8, 1)


def test_scan_writes_checkpoints_and_resumes(tmp_path):
    case, L = Case("open", **RATES), 2
    fields, y = [-0.3, 0.0, 0.4], -0.1
    out = tmp_path / "run"
    lines = []
    rows = scan(case, L, fields, y, out, bond=8, sweeps=2, dev=device("cpu"), log=lines.append)
    assert len(lines) == 3 and list(rows[0]["model"]) == [
        "bc",
        "px",
        "py",
        "bx",
        "by",
        "physics",
        "L",
        "x",
        "y",
    ]
    exact = [dense_pair(case, L, x, y)[0] for x in fields]
    assert np.max(abs(np.array([row["theta"] for row in rows]) - exact)) < 1e-8
    with open(out / "scan.csv", newline="") as handle:
        table = list(csv.reader(handle))
    assert table[0] == list(COLUMNS) and len(table) == 4
    assert [float(line[0]) for line in table[1:]] == fields
    assert (out / "manifest.json").exists() and all(
        (out / f"point_{i:02d}/{f}").exists() for i in range(3) for f in ("right.npz", "left.npz")
    )
    first = {i: (out / f"point_{i:02d}/result.json").read_text() for i in range(3)}
    again = scan(case, L, fields, y, out, bond=8, sweeps=2, dev=device("cpu"), log=None)
    assert again == rows  # nothing was recomputed
    assert all(
        (out / f"point_{i:02d}/result.json").read_text() == text for i, text in first.items()
    )
    with pytest.raises(ValueError, match="different settings"):
        scan(case, L, fields, y, out, bond=16, sweeps=2, dev=device("cpu"))
    with pytest.raises(ValueError, match="fixed particle number"):
        scan(Case("periodic"), L, fields, y, tmp_path / "other", bond=8, dev=device("cpu"))
    with pytest.raises(ValueError, match="strictly increasing"):
        scan(case, L, [0.0, 0.4, -0.3], y, tmp_path / "other", bond=8, dev=device("cpu"))
