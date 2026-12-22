"""Compare a classical periodic strip with its exact finite-width spectrum."""
from cpmps.ising import KC, cylinder_logs, strip

for width in (4, 8, 12, 16):
    row = strip(width, K=KC, bond=16)
    even, odd = cylinder_logs(width, KC, KC)
    print(
        f"W={width:2d}  p={row['p']:.10f}  exact={even/width:.10f}  "
        f"gap={row['gap']:.9f}  exact={even-odd:.9f}"
    )
