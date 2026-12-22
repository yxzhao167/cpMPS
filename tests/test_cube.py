import numpy as np
import pytest

from cpmps import device
from cpmps.nonhermitian import Case, dense_mpo, ed_generator, mpo, scan


def test_cube_currents_and_reservoir_signs():
    case = Case(px=0.99, py=0.99, pz=0.99)
    x, y, z = 0.3, -0.5, -1.0
    _, g = ed_generator(case, 2, x, y, z=z)
    np.testing.assert_allclose(dense_mpo(mpo(case, 2, x, y, z=z)), g, atol=1e-13)
    assert g[1, 0] == pytest.approx(0.5 * (np.exp(x) + np.exp(-y) + np.exp(-z)))
    assert g[16, 1] == pytest.approx(0.99 * np.exp(z))
    assert g[0, 0] == pytest.approx(-12)
    h = 1e-5
    for i, axis in enumerate("xyz"):

        def matrix(step):
            a, b, c = np.array([x, y, z]) + np.eye(3)[i] * step
            return ed_generator(case, 2, a, b, z=c)[1]

        derivative = dense_mpo(mpo(case, 2, x, y, axis, z=z))
        np.testing.assert_allclose(derivative, (matrix(h) - matrix(-h)) / (2 * h), atol=1e-9)


def test_cube_scan(tmp_path):
    case = Case(px=0.7, py=0.7, pz=0.7)
    rows = scan(case, 2, [0.0, 0.1], -0.1, tmp_path, dev=device("cpu"), z=-0.1, bond=32, sweeps=4)
    for row in rows:
        g = ed_generator(case, 2, row["x"], -0.1, z=-0.1)[1]
        assert row["theta"] == pytest.approx(np.linalg.eigvals(g).real.max(), abs=1e-8)
        assert max(row["left_res"], row["right_res"]) < 2e-5
        assert row["psi_site"] == pytest.approx(row["theta"] / 8)
    assert "j_z_site" in (tmp_path / "scan.csv").read_text()
