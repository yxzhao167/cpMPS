# cpMPS

**Coupled matrix product states** for large deviations in stochastic lattice models and transfer spectra of classical Ising systems.

[Model conventions and diagnostics](docs/models.md) · [Examples](examples) · [MIT license](LICENSE)

cpMPS represents two competing states with a shared set of tensors. Each two-site sweep optimizes both states together. Diagonalizing the generator in this subspace gives the leading eigenvalues and their splitting. For ASEP, separate left and right chains yield biorthogonal currents. For classical Ising, block power iteration propagates the even and odd spin-flip sectors together.

| Model | Geometry | Main outputs |
| --- | --- | --- |
| Fredrickson–Andersen (FA) | Open chains, squares, cubes | Activity SCGF, activity, low-occupation weight, Ritz gap |
| East | Open chains, squares, cubes | Activity SCGF, activity, low-occupation weight, Ritz gap |
| SSEP | Open chains, squares, cubes | Activity SCGF and gap, with particle–hole paired candidates |
| ASEP | Open squares and cubes | Current SCGF, currents, left and right residuals |
| Classical Ising | Periodic strips in 2D and cylinders in 3D | Pressure and inverse longitudinal correlation length at zero field |

## Install

Run these commands from the repository root with Python 3.10 or newer.

```bash
python -m pip install -e ".[test]"
python -m pytest -q
python examples/quickstart.py
```

The package uses NumPy, SciPy and PyTorch. Stochastic solvers run in double precision and select CUDA when available. Use `--device cpu` for CPU execution. The Ising routines use NumPy and SciPy on CPU.

## First calculation

The origin of this 3 × 3 FA lattice is fixed. The other eight sites form the MPS chain. The example optimizes the same two targets over three increasing biases.

```python
from cpmps import Model, scan

rows = scan(Model("fa", L=3, dim=2), [0.1, 0.2, 0.3], "runs/fa3", bond=32)
last = rows[-1]
print(last["theta"][0], last["activity_per_site"][0], last["residual"])
```

At the last bias expect approximately `-0.71634742` for the total scaled cumulant generating function (SCGF) and `0.07026240` for the activity per site.

## Command line

Use `cpmps` or `python -m cpmps` to run a calculation. The first two commands scan the FA model and certify the saved states.

```bash
cpmps scan --model fa --L 3 --start 0.1 --stop 0.3 --points 3 --bond 32 --out runs/fa_cli
cpmps certify --run runs/fa_cli --L 3 --point 0 1 2 --goal 0.99
cpmps scan --model east --dim 1 --L 6 --c 0.3 --start 0 --stop 0.2 --points 3 --bond 16 --out runs/east
cpmps scan --model ssep --dim 3 --L 2 --start 0 --stop 0.2 --points 3 --bond 32 --out runs/ssep
cpmps asep --L 2 --y -0.5 --start -0.1 --stop 0.1 --points 3 --bond 8 --out runs/asep
cpmps asep --L 2 --px 0.99 --py 0.99 --pz 0.99 --y -1 --z -1 --start 0 --stop 0.1 --points 2 --bond 32 --sweeps 4 --out runs/cube
cpmps ising --width 8 --bond 16
cpmps ising --dim 3 --width 3 --K 0.22 --bond 8 --steps 4
```

Each scan saves its settings in `manifest.json`, a summary in `scan.csv` and per-point results and checkpoints in `point_XX/`. Repeating the command resumes the scan. Ising commands print JSON.

## Ising strip benchmark

```bash
python examples/ising.py
```

At the square-lattice critical coupling, the width-16 strip with compression cap 16 gives a pressure of about **0.9307200192**. The exact finite-strip value is **0.9307203762**. The example compares both pressure and spectral gap across four widths. The finite-strip reference isolates truncation error from finite-size effects.

## Code map

- [Shared-state sweeps](cpmps/mps.py), [contractions](cpmps/contractions.py) and [Ritz measurements](cpmps/ritz.py) implement the coupled solver.
- [Models](cpmps/models.py), [seeds](cpmps/states.py), [candidate states](cpmps/candidates.py) and [scans](cpmps/scan.py) cover the reversible generators.
- [Non-Hermitian solver](cpmps/nonhermitian) implements the ASEP generator and its transpose.
- [Ising](cpmps/ising.py) implements transfer matrices, parity projection and finite-strip references.
- [Certification](cpmps/certify) estimates a fidelity lower bound for 2D FA at concentration 1/2.
- [Tests](tests) check operator entries, derivatives, residuals, exact spectra and checkpoint resumption.
