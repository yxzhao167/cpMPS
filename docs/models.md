# Models and numerical checks

## Shared targets

The stochastic routines store a frame with shapes `(k, 2, D₁), (D₁, 2, D₂), …, (Dₙ₋₁, 2, 1)`. The first index selects a target. The remaining tensors are shared. After adding candidate directions, a generalized Ritz problem with the overlap metric selects two states. A block Davidson solver or dense local diagonalization updates both states. A joint singular value decomposition truncates each bond. Chain site zero is the least significant bit of a dense configuration index.

## Activity bias

Write the symmetrized tilted generator as $H_s=e^{-s}T-R$, where $R$ is diagonal and contains the original escape rates. The two largest Ritz values are $\theta_0$ and $\theta_1$. The total gap estimate is $\theta_0-\theta_1$. The normalization volume $N=L^d$ includes any pinned site.

| Output | Definition |
| --- | --- |
| `theta` | Two total Ritz values in descending order |
| `ritz_gap` | Total splitting, with no volume division |
| `residual` | Full residual norms for the two states |
| `low` | Probability of at most `nmax` occupied mobile sites, default 4 |
| `activity_per_site`, `jump_per_site` | $\langle e^{-s}T\rangle/N=-\theta'(s)/N$ for an exact state |
| `escape_per_site` | $\langle R\rangle/N=(\langle e^{-s}T\rangle-\theta)/N$ |
| `susceptibility` | Negative numerical derivative of leading activity per site at interior points. Endpoints are NaN in the CSV. |

In FA the facilitation is the number of occupied nearest neighbors. East counts occupied predecessors along the lattice axes. Legal flips use creation rate $c$ and annihilation rate $1-c$, multiplied by the facilitation. The symmetrized off-diagonal amplitude per facilitator is $e^{-s}\sqrt{c(1-c)}$. In squares and cubes the occupied origin is fixed. The East chain fixes its first site.

**FA chains.** All sites are mobile with empty exterior neighbors. The isolated vacuum would otherwise dominate at positive bias. The scan lowers it by 4 during optimization and subtracts its amplitude before measuring with the unmodified operator. `Model.mpo` alone includes the vacuum. Use `scan` for physical chain calculations. One extra bond channel can appear in the projected checkpoint. The two targets span the nonempty sector without a reflection-parity restriction. The subleading value can be reflection odd. A gap restricted to the even sector requires a separate symmetry calculation.

**SSEP.** Bulk exchanges have unit rate. Injection and removal each have rate 1/2 per reservoir channel. Each chain end or square boundary site has one channel, including square corners. A cube has one channel per exposed face. The initial second target is a diffusion mode. At positive bias the search can add a variational product state and its particle–hole conjugate.

## Current bias

ASEP orders sites as $i=x+Ly+L^2z$ with zero-based coordinates. A positive bulk hop along axis $a$ has weight $p_a e^{\lambda_a}$, and its reverse has weight $(1-p_a)e^{-\lambda_a}$. Escape rates on the diagonal stay unchanged. Each exposed face has a reservoir. Default injection and removal rates are 1/2.

**Reservoir signs matter.** At the low-coordinate face the injection factors are $e^{\lambda_x}$ along x and $e^{-\lambda_a}$ along y and z. At the high face the signs reverse. Removal always has the opposite sign to injection. This follows the project implementation. With custom `b`, the rate in the positive counting direction is `b`, and in the reverse direction it is `1-b`.

```python
from cpmps.nonhermitian import Case, scan

case = Case(px=.99, py=.99, pz=.99)
rows = scan(case, 2, [0., .1], y=-1., z=-1., out="runs/cube_api", bond=32, sweeps=4)
```

The left and right frames are optimized separately. The current per site is the left–right expectation of the derivative MPO divided by the overlap and volume. Check `left_res`, `right_res`, `overlap` and agreement of the two Ritz values. A small overlap amplifies errors. The biorthogonal SCGF has no variational bound. Periodic and reflecting generators are available for operator tests. Scans require open boundaries.

## Classical Ising

For a row or plane $u$ of spins $\pm1$, let $B(u)$ sum spin products over in-plane periodic nearest-neighbor bonds. The zero-field symmetric transfer matrix is

$$
T_{uv}=\exp\{K[B(u)/2+u\cdot v+B(v)/2]\}.
$$

The two target columns live at the right boundary in this NumPy backend. A global spin flip projects them into even and odd sectors. The bond cap applies during compression, and projection can double the stored bond dimension. For a cross section of $A$ spins, `p` is $\log(\lambda_{\rm even})/A$ and `gap` is $\log(\lambda_{\rm even}/|\lambda_{\rm odd}|)$. In 2D, `strip` measures the final state without another truncation. The reference `cylinder_logs` returns exact finite-width log eigenvalues. Only the optional `audit` routine expands the state vector.

In 3D, `Cylinder(L, K).train(D, budget)` uses a periodic $L\times L$ plane with $L\ge3$. Compare the estimates at contraction caps $2D,3D,4D$ and inspect the state movement history. Increase the iteration budget and training bond until the estimates stabilize.

## Accuracy and certification

Compare multiple bond dimensions, sweep counts and initializations. A small error in the leading eigenvalue per site can coexist with a large error in phase weights. If either residual is comparable to the splitting, treat the gap as unresolved. Even small residuals alone cannot exclude missing levels.

The `certify` command applies only to pinned square FA at $c=1/2$ and $s\ge0$. It combines a strip count of the third level with the residual Gram matrix. Inspect `certify.json` for the lower bound on squared overlap, its status and any limiting step. Failure to reach a goal can reflect insufficient spectral separation or the memory budget. The CLI returns a nonzero status if any requested point misses its goal. Use separate cache directories for unrelated runs.

## Changes from 0.2

Earlier `activity_per_site` values were mean escape rates. They correspond to `escape_per_site` in 0.3. For older records use `jump_per_site` as the activity and recompute its derivative for susceptibility. The manifest now records the field grid and random seed for reversible scans. Start a new output directory for 0.3. The checkpoint tensor format remains `cpmps/1`.
