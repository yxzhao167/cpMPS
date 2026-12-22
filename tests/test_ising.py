"""Zero-field transfer benchmarks independent of the tensor truncation."""
import numpy as np
import pytest

from cpmps.ising import KC, Cylinder, strip, train, audit, cylinder_logs, gram


@pytest.mark.parametrize("K", [0.35, KC, 0.54])
def test_strip(K):
    width = 6
    result = strip(width, K, 16)
    e, o = cylinder_logs(width, K, K)
    assert result["gap"] == pytest.approx(e - o, abs=1e-9)
    assert result["p"] == pytest.approx(e / width, abs=1e-10)
    states, _, _ = train(width, K, 16)
    ref = audit(states, K)
    assert max(ref["relative_residual"]) < 1e-6
    assert result["p"] == pytest.approx(ref["p"], abs=1e-12)


def test_cylinder_against_explicit_transfer():
    K = 0.22
    cylinder = Cylinder(3, K)
    result, state = cylinder.train(8, 4, return_state=True)
    np.testing.assert_allclose(gram(state, state), np.eye(2), atol=1e-11)
    spins = 1.0 - 2 * ((np.arange(512)[:, None] >> np.arange(8, -1, -1)) & 1)
    row = sum(spins[:, i] * spins[:, j] for i, j in cylinder.edges)
    transfer = np.exp(K * (spins @ spins.T + (row[:, None] + row[None, :]) / 2))
    psi = state[0][0]
    for core in state[1:]:
        psi = (psi @ core.reshape(len(core), -1)).reshape(-1, core.shape[-1])
    np.testing.assert_allclose(psi[::-1], psi * [1, -1], atol=1e-12)
    even, odd = np.diag(psi.T @ transfer @ psi)
    value = result["evaluations"][-1]
    assert value["p"] == pytest.approx(np.log(even) / 9, abs=1e-10)
    assert value["gap"] == pytest.approx(np.log(even / odd), abs=1e-10)
