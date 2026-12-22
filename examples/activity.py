"""Compare three reversible models on the same grid of activity biases."""
from pathlib import Path
from cpmps import Model, scan

for model in (Model("fa", 6, 1, 0.3), Model("east", 6, 1, 0.3), Model("ssep", 6, 1)):
    rows = scan(
        model,
        [0.0, 0.05, 0.1],
        Path("runs") / f"{model.name}_chain6",
        bond=16,
        sweeps=(3, 2),
        log=None,
    )
    for row in rows:
        print(
            f"{model.name:4s} s={row['s']:.2f}  theta={row['theta'][0]:.9f}  "
            f"activity/N={row['activity_per_site'][0]:.9f}  gap={row['ritz_gap']:.9f}"
        )
