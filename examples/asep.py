"""Open-boundary exclusion process: biorthogonal coupler DMRG over the bias along x.

Run from the repository root:  python examples/asep.py [output directory]
"""
import sys
from pathlib import Path

from cpmps.contractions import device
from cpmps.nonhermitian import Case, scan

out = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/asep_L2")
case = Case("open", px=0.9, py=0.9, bx=0.5, by=0.5)
rows = scan(case, 2, [-0.5, -0.25, 0.0, 0.25, 0.5], -0.5, out, bond=8, sweeps=2, dev=device())
for row in rows:
    print(
        f"x={row['x']:+.2f}  theta/N={row['psi_site']:.10f}  Jx/N={row['j_x_site']:.8f}  "
        f"residual={max(row['right_res'], row['left_res']):.1e}"
    )
