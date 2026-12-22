"""Forward scan of the FA model in the bias, then certification of its principal states.

Run from the repository root:  python examples/scan_and_certify.py [output directory]
The scan walks from the active phase to the inactive one.  At every field the coupler of
the previous field is enriched with a low-escape candidate, so the scan can follow the
branch switch.  The certification bounds the overlap of the leading Ritz state with the
true principal state independently of the sweep.
"""
import sys
from pathlib import Path

from cpmps import Model, load_frame, scan
from cpmps.certify import audit
from cpmps.contractions import device
from cpmps.io import read_metadata

out = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/fa_L3")
model = Model("fa", 3, 2)
dev = device()
fields = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]  # from the active phase to the inactive one
rows = scan(model, fields, out, bond=32, sweeps=(4, 2), dev=dev)

run = Path(out)
for point in (0, len(fields) // 2, len(fields) - 1):
    # Every bias is certified on its own; certified strip counts are shared through the cache.
    path = run / f"point_{point:02d}" / "coupler.npz"
    s = read_metadata(path)["s"]
    report = audit(
        [load_frame(path, dev, model.n)],
        model.L,
        s,
        goal=0.99,
        rounds=2,
        dev=dev,
        cache=run / "spectrum",
        names=[f"point_{point:02d}"],
    )
    row = report["states"][0]
    print(f"point_{point:02d}  s={s:.2f}  F_lower={row['F_lower']:.10f}  status={row['status']}")
