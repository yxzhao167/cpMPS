"""One field of the two-dimensional FA model: optimize a coupler and measure it.

Run from the repository root:  python examples/quickstart.py
"""
from cpmps import FieldOperators, Model, device, measure, seed, sweep

model = Model("fa", 3, 2)  # 3 x 3 lattice, the origin site pinned occupied
s = 0.3  # activity bias
dev = device()  # CUDA when available, otherwise CPU

ops = FieldOperators(model.mpo(s), dev, jumps=model.mpo(s, jumps_only=True))
frame = seed(model, dev)  # uniform product state and a random partner
for trip in range(3):
    frame, residual = sweep(frame, ops.sweep, bond=32)

row, coefficients, _ = measure(frame, ops, model.volume)
print(f"theta            {row['theta'][0]:.12f}   (scaled cumulant generating function)")
print(f"theta per site   {row['theta'][0]/model.volume:.12f}")
print(f"gap to partner   {row['ritz_gap']:.3e}")
print(
    f"residual         {row['residual'][0]:.3e}   (of the leading state; its partner is less accurate)"
)
print(f"activity / site  {row['activity_per_site'][0]:.12f}   (= -(d theta / d s) / N)")
