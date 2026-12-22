"""Forward scan: exactness on a small lattice, monotonicity and resumption."""
import json
import os
import time

import numpy as np
import pytest

from cpmps import Model
from cpmps.contractions import device
from cpmps.reference import dense_generator, principal_states
from cpmps.scan import load_rows, scan

FIELDS = np.geomspace(1e-3, 1.0, 6)


@pytest.mark.parametrize(
    "model",
    [
        Model("fa", 3, 2),
        Model("east", 3, 2),
        Model("ssep", 3, 2),
        Model("fa", 2, 3),
        Model("ssep", 2, 3),
    ],
    ids=lambda m: f"{m.name}{m.dim}d_L{m.L}",
)
def test_scan_is_exact_on_a_small_lattice(model, tmp_path):
    dev = device("cpu")
    rows = scan(model, FIELDS, tmp_path / "run", bond=32, sweeps=(3, 2), dev=dev, log=None)
    assert len(rows) == 6
    for row in rows:
        values = principal_states(dense_generator(model, row["s"]))[0]
        assert np.max(abs(np.array(row["theta"]) - values)) < 2e-8, row
        assert max(row["residual"]) < 2e-6
    theta = np.array([row["theta"][0] for row in rows])
    low = np.array([row["low"][0] for row in rows])
    assert np.all(np.diff(theta) < 0)  # the SCGF decreases with the bias
    if model.pinned:
        assert np.all(np.diff(low) >= -1e-9)  # the pinned models lose activity
    assert np.isnan(rows[0]["susceptibility"]) and np.all(
        rows[1:-1][i]["susceptibility"] > 0 for i in range(4)
    )
    assert (tmp_path / "run" / "scan.csv").exists()
    assert len((tmp_path / "run" / "scan.csv").read_text().splitlines()) == 7
    assert json.loads((tmp_path / "run" / "complete.json").read_text())["count"] == 6


def test_scan_resumes_without_recomputing(tmp_path):
    dev = device("cpu")
    out = tmp_path / "run"
    first = scan(Model("fa", 3, 2), FIELDS, out, bond=32, sweeps=(3, 2), dev=dev, log=None)
    stamps = {p: p.stat().st_mtime_ns for p in out.glob("point_*/result.json")}
    time.sleep(0.01)
    again = scan(Model("fa", 3, 2), FIELDS, out, bond=32, sweeps=(3, 2), dev=dev, log=None)
    assert {p: p.stat().st_mtime_ns for p in out.glob("point_*/result.json")} == stamps
    assert [r["theta"] for r in again] == [r["theta"] for r in first]
    assert load_rows(out) == again or [r["s"] for r in load_rows(out)] == [r["s"] for r in again]


def test_scan_rejects_a_directory_with_other_settings(tmp_path):
    dev = device("cpu")
    out = tmp_path / "run"
    scan(Model("fa", 3, 2), FIELDS[:3], out, bond=32, sweeps=(2, 1), dev=dev, log=None)
    with pytest.raises(ValueError):
        scan(Model("fa", 3, 2), FIELDS[:3], out, bond=16, sweeps=(2, 1), dev=dev, log=None)
    with pytest.raises(ValueError):
        scan(
            Model("fa", 3, 2),
            FIELDS[::-1],
            tmp_path / "other",
            bond=16,
            sweeps=(2, 1),
            dev=dev,
            log=None,
        )
