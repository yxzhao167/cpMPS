"""Open chains, physical sectors, and independent SCGF derivatives."""
import numpy as np
import pytest

from cpmps import Model, device, load_frame, scan, wavefunction
from cpmps.contractions import array
from cpmps.reference import dense_generator, dense_mpo


@pytest.mark.parametrize("name", ["fa", "east", "ssep"])
def test_chain_spectrum_and_activity(tmp_path, name):
    model = Model(name, 6, 1, 0.5 if name == "ssep" else 0.3)
    assert model.n == 6 - int(name == "east")
    start = int(name == "fa")

    def spectrum(s):
        return np.linalg.eigvalsh(dense_generator(model, s)[start:, start:])[::-1]

    dev = device("cpu")
    rows = scan(model, [0.0, 0.15, 0.4], tmp_path, bond=24, sweeps=(3, 2), dev=dev, nmax=2)
    for i, row in enumerate(rows):
        s = row["s"]
        np.testing.assert_allclose(dense_mpo(model.mpo(s)), dense_generator(model, s), atol=1e-13)
        np.testing.assert_allclose(row["theta"], spectrum(s)[:2], atol=1e-9)
        if start:
            frame = load_frame(tmp_path / f"point_{i:02d}" / "coupler.npz", dev)
            np.testing.assert_allclose(array(wavefunction(frame))[0], 0, atol=1e-13)
        h = 1e-5
        activity = (spectrum(s - h)[0] - spectrum(s + h)[0]) / (2 * h * model.volume)
        assert row["activity_per_site"][0] == pytest.approx(activity, abs=1e-8)
        assert row["escape_per_site"][0] == pytest.approx(
            activity - row["theta"][0] / model.volume, abs=1e-8
        )
    with pytest.raises(ValueError, match="different settings"):
        scan(model, [0.0, 0.15], tmp_path, bond=24, sweeps=(3, 2), dev=dev, nmax=2)
