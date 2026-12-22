"""Certified accuracy of a principal state from its residual Gram matrix.

``assess`` combines three inputs for a coupler at a fixed bias:

* ``E``: the two lowest Ritz values of ``-H_s`` in ascending order,
* ``G``: their full residual Gram matrix ``< (H_s + E_i) (H_s + E_j) >``, which includes the
  part of the residual outside the coupler space,
* ``B``: a certified lower bound on the third lowest eigenvalue of ``-H_s``.

It returns an upper bound on the weight of the leading Ritz state outside the coupler
space, an upper bound on its mixing angle inside that space, and the resulting numerical
lower bound ``F_lower`` on its squared overlap with the true principal state.
"""
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq

from ..ritz import solve

SHIFT = -0.48  # numerical centring of the FA spectrum
ENERGY_PAD = 3e-12  # allowances of the matrix elements
GRAM_PAD = 2e-12

STATUS = {
    "pass": "the requested fidelity lower bound is reached",
    "third_level_unresolved": "the independent spectral bound cannot exclude a third state yet",
    "coupler_subspace_unresolved": "the weight outside the coupler space is too large",
    "mixing_unresolved": "the mixing angle inside the coupler space limits the accuracy",
    "numerical_resolution": "the coupler gap has reached the numerical allowance",
}


def sym(matrix):
    return (matrix + matrix.T) * 0.5


def assess(E, G, B, goal, eg=ENERGY_PAD, rg=GRAM_PAD):
    """Fidelity lower bound of the leading Ritz state; see the module docstring."""
    delta = float(E[1] - E[0])
    G = G + rg * np.eye(2)
    row = dict(
        ritz=E.tolist(),
        scgf_ritz=-E[0],
        ritz_gap=delta,
        residuals=np.sqrt(np.maximum(np.diag(G) - rg, 0)).tolist(),
        gram=(G - rg * np.eye(2)).tolist(),
        F_lower=0.0,
    )
    if B is None or B <= E[1] + eg:
        return {**row, "status": "third_level_unresolved"}
    eta = float(np.sum(np.diag(G) / (B - E - eg) ** 2))
    g = B * (1 - eta) - E[0] - eg
    row.update(E3_lower=B, complement_gap=g)
    if g <= 0:
        return {**row, "status": "coupler_subspace_unresolved"}
    rho = np.linalg.eigvalsh(G)[-1]
    delta_lo = delta - 2 * eg
    out = rho / g**2
    row.update(
        scgf_interval=[-E[0] - eg, -E[0] + eg + rho / g],
        outside_probability_upper=out / (1 + out),
        self_energy_norm_upper=rho / g,
    )
    # Ground and second Ritz energy bounds use distinct distances to the complement.
    if g > delta + 2 * eg:
        row["gap_interval"] = [
            max(0.0, delta_lo - rho / (g - delta - 2 * eg)),
            delta + 2 * eg + rho / g,
        ]
    if delta_lo <= 0:
        return {**row, "status": "numerical_resolution"}
    M = G / g
    if delta_lo <= M[1, 1]:
        return {**row, "status": "mixing_unresolved"}

    def slack(beta):
        t = (M[1, 1] - M[0, 0]) * np.sin(beta) + 2 * abs(M[0, 1]) * np.cos(beta)
        return delta_lo * np.sin(beta) - 0.5 * (
            t + np.hypot(t, 2 * np.sqrt(max(0.0, np.linalg.det(M))))
        )

    angle = min(np.pi / 2, brentq(slack, 0, np.pi / 2) + 1e-10) / 2
    F = float(np.cos(angle) ** 2 / (1 + out))
    row.update(F_lower=F, angle_deg=np.degrees(angle))
    if F >= goal:
        status = "pass"
    elif out / (1 + out) > 1 - goal:
        status = "coupler_subspace_unresolved"
    else:
        status = "mixing_unresolved"
    return {**row, "status": status, "action": STATUS[status]}


def response(m, nbase, shift, eg=ENERGY_PAD, rg=GRAM_PAD):
    """Galerkin estimate of the 2x2 self-energy at the first Ritz value.

    ``m`` holds the moments ``(S, H, HH)`` of a basis whose first ``nbase`` vectors are
    the original coupler; the remaining vectors are response directions.  The remaining
    defect is computed from the full second moment, so it includes what the enlarged basis
    does not represent.
    """
    S, H, HH = m
    if not 2 <= nbase < len(S):
        raise ValueError("response prefix outside joint basis")
    pre = tuple(x[:nbase, :nbase] for x in m)
    E, G, C, rank = solve(pre, shift)
    U = np.zeros((len(S), 2))
    U[:nbase] = C
    W = np.eye(len(S)) - U @ (U.T @ S)
    v, V = eigh(sym(W.T @ S @ W))
    W = W @ (V[:, v > 1e-11] / np.sqrt(v[v > 1e-11]))
    # Centre the physical positive operator directly in its shifted representation.
    h0 = -(E[0] + shift)
    A = h0 * S - H
    AA = HH - 2 * h0 * H + h0 * h0 * S
    T = sym(W.T @ A @ W)
    coupling = W.T @ A @ U
    if not len(T) or np.linalg.eigvalsh(T)[0] <= eg:
        raise ValueError("unresolved response denominator")
    X = W @ np.linalg.solve(T, coupling)
    low = sym(coupling.T @ (W.T @ S @ X))
    # Q (K - e1) (U - X) is the actual linear-system residual, including outside the basis.
    Y = U - X
    cross = U.T @ A @ Y
    defect = sym(Y.T @ AA @ Y - cross.T @ cross)
    if np.linalg.eigvalsh(defect)[0] < -rg:
        raise ValueError("invalid response defect")
    return E, G, low, defect
