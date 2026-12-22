"""Exercise the installed entry point's argument handling on CPU."""
import json
import pytest
from cpmps.cli import main


def test_ising(capsys):
    assert main(["ising", "--width", "4"]) == 0
    assert json.loads(capsys.readouterr().out)["gap"] > 0


def test_certify_rejects_other_rates(tmp_path):
    main(
        [
            "scan",
            "--model",
            "fa",
            "--L",
            "3",
            "--c",
            "0.3",
            "--start",
            "0.01",
            "--stop",
            "0.02",
            "--points",
            "2",
            "--bond",
            "16",
            "--sweeps",
            "1",
            "1",
            "--out",
            str(tmp_path),
            "--device",
            "cpu",
        ]
    )
    with pytest.raises(SystemExit, match="c=0.5"):
        main(["certify", "--run", str(tmp_path), "--L", "3", "--point", "0", "--device", "cpu"])
