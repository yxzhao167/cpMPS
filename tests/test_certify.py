"""Fixed-field certification against exact diagonalization."""
import json

import numpy as np
from cpmps.contractions import array
import pytest
from scipy.linalg import eigh, svd

from cpmps import Model
from cpmps.contractions import device, tensor
from cpmps.certify import audit, assess
from cpmps.certify import spectrum
from cpmps.mps import wavefunction
from cpmps.reference import dense_generator, principal_states


def checkpoint(vectors, n):
    """Exact matrix product tensors of ``vectors`` (one column per target)."""
    t = vectors.reshape((2,) * n + (2,), order="F").transpose((n, *range(n)))
    bond, tail = 1, {}
    for i in reversed(range(1, n)):
        u, ss, v = svd(t.reshape(-1, 2 * bond), full_matrices=False)
        bond, tail[f"t{i}"] = len(ss), v.reshape(len(ss), 2, bond)
        t = u * ss
    first = t.reshape(2, 2, bond)
    return [tensor(first, "cpu")] + [tensor(tail[f"t{i}"], "cpu") for i in range(1, n)]


def test_audit_reaches_the_goal_by_residual_enrichment(tmp_path):
    model = Model("fa", 3, 2)
    s, goal = 0.02, 0.999999
    K = dense_generator(model, s)
    values, V = principal_states(K, 3)
    vectors = V[:, :2] * np.cos(0.045) + V[:, 2:4] * np.sin(0.045)  # 0.2 % infidelity
    frame = checkpoint(vectors, model.n)
    report = audit(
        [frame],
        model.L,
        s,
        goal=goal,
        rounds=2,
        dev=device("cpu"),
        cache=tmp_path / "spectrum",
        fresh=True,
        memory_mib=512,
        return_frames=True,
    )
    state = report["states"][0]
    assert report["status"] == "pass" and report["F_min"] >= goal
    assert state["trajectory"][0]["F_lower"] < goal  # the raw coupler is not enough
    assert state["trajectory"][1]["accepted"]
    assert state["trajectory"][-1]["F_lower"] < 1.0 and state["F_lower"] >= goal
    # The bound never exceeds the truth, before and after the enrichment.
    assert state["trajectory"][0]["F_lower"] <= np.cos(0.045) ** 2 + 1e-9
    final = report["final_frames"][0]
    from cpmps import FieldOperators
    from cpmps.contractions import tensor
    from cpmps.ritz import solve

    ops = FieldOperators(model.mpo(s), device("cpu"), shift=-0.48)
    coefficients = solve(ops.moments(final), -0.48)[2]
    psi = array(wavefunction(final, tensor(coefficients, device("cpu"))))
    exact = (V[:, 0] @ psi[:, 0]) ** 2
    assert exact >= state["F_lower"] - 1e-9 and exact >= goal
    assert all(source["E3_lower"] <= -values[2] + 1e-9 for source in report["spectral_sources"])
    # Resuming from the cache reproduces the bound without a new count.
    files = sorted((tmp_path / "spectrum").rglob("*.json"))
    again = audit(
        [frame], model.L, s, goal=goal, rounds=0, dev=device("cpu"), cache=tmp_path / "spectrum"
    )
    assert again["spectral_sources"] and again["states"][0]["status"] != "pass"
    assert sorted((tmp_path / "spectrum").rglob("*.json")) == files  # nothing recomputed
    assert abs(again["states"][0]["F_lower"] - state["trajectory"][0]["F_lower"]) < 1e-12


def test_assess_is_a_bound_on_small_systems():
    dev = device("cpu")
    for L, s in ((3, 0.02), (3, 0.3)):
        model = Model("fa", L, 2)
        K = dense_generator(model, s)
        values, V = principal_states(K, 4)
        for angle in (0.0, 0.03, 0.2):
            vectors = V[:, :2] * np.cos(angle) + V[:, 2:4] * np.sin(angle)
            frame = checkpoint(vectors, model.n)
            report = audit([frame], L, s, goal=0.5, rounds=0, dev=dev, fresh=True, memory_mib=512)
            state = report["states"][0]
            exact = np.cos(angle) ** 2
            if state["status"] == "pass":
                assert state["F_lower"] <= exact + 1e-9


def test_sparse_strip_spectra_match_dense_diagonalization():
    s = 0.02
    Z = round(np.exp(-s) * 2**36) / 2**36
    for y in (0, 1):
        h, sites = spectrum.rectangle(4, y, 2, 0, 4, Z)
        ee, VV, d, err = spectrum.sparse_strip(4, y, Z, 0.708, h, sites, 512 * 2**20)
        reference = eigh(h.toarray(), eigvals_only=True)
        reference = reference[reference < 0.708]
        assert len(reference) == len(ee) and np.max(abs(reference - ee)) < 1e-10


def test_odd_lattice_index_order():
    rng = np.random.default_rng(310)
    left, right = [], []
    for size in (16, 32, 32, 32, 32):
        left.append(rng.normal(size=size))
        right.append(rng.normal(size=size))

    def layer(rows, groups):
        pool = []
        for g in groups:
            v = rows[g[0]] if len(g) == 1 else np.kron(rows[g[1]], rows[g[0]])
            pool.append((np.zeros(1), v[:, None], 0.0, 0.0))
        return pool

    A, B = spectrum.strips.groups(5)
    o = spectrum.overlap(
        5, layer(left, A), layer(right, B), np.zeros((1, len(A)), int), np.zeros((1, len(B)), int)
    )
    expect = np.prod([a @ b for a, b in zip(left, right)])
    assert abs(o.item() / expect - 1) < 1e-11


def test_memory_budget_stops_the_count(tmp_path):
    with pytest.raises(spectrum.Limit, match="starting workspace"):
        spectrum.build(10, 0.005, 0.6, 64 * 2**20, tmp_path / "unexpected.json")
    assert not (tmp_path / "unexpected.json").exists()
