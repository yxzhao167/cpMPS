"""Ritz steps on shared targets: selection, projection and measurement.

Energies are reported as ``theta``, the largest eigenvalue of the tilted generator and
its first competitor.  For an exact eigenstate ``-d theta / d s`` is the dynamical
activity per unit time.
"""
import numpy as np
import torch
from scipy.linalg import eigh

from .contractions import array, gram, tensor

GRAM_PAD = 2e-12


def sym(matrix):
    return (matrix + matrix.T) * 0.5


def low_gram(frame, nmax=4):
    """Gram matrix of the targets projected onto at most ``nmax`` occupied sites."""
    env = frame[0].new_ones((1, 1, 1))
    for site in reversed(frame):
        x, y = site.unbind(1)
        zero = x @ env @ x.T
        one = y @ env @ y.T
        h = env.new_zeros((min(len(env) + 1, nmax + 1), len(x), len(x)))
        h[: len(env)] += zero
        h[1:] += one[: len(h) - 1]
        env = h
    return sym(array(env.sum(dim=0)))


def solve(m, shift=0.0, cut=1e-11):
    """Two leading Ritz pairs from the moments ``(S, H, HH)`` of a coupler.

    ``H`` and ``HH`` are the moments of ``H_s - shift`` and of its square.  Returns the
    two lowest eigenvalues of ``-H_s`` in ascending order, the full residual Gram matrix
    (which includes the part of the residual outside the coupler space), the Ritz
    coefficients with the leading state first, and the numerical rank of the metric.
    """
    S, H, HH = m
    x, v = eigh(S)
    if x[0] < -cut or np.count_nonzero(x > cut) < 2:
        raise ValueError("invalid metric or fewer than two independent states")
    W = v[:, x > cut] / np.sqrt(x[x > cut])
    e, c = eigh(sym(W.T @ H @ W))
    U = W @ c[:, -1:-3:-1]
    e, c = eigh(sym(U.T @ H @ U), sym(U.T @ S @ U))
    U = U @ c[:, ::-1]
    e = e[::-1]
    G = sym(U.T @ HH @ U) - np.diag(e * e)
    if np.linalg.eigvalsh(G)[0] < -GRAM_PAD:
        raise ValueError(
            "the full residual Gram matrix is inconsistent with its numerical allowance"
        )
    if np.linalg.norm(U.T @ S @ U - np.eye(2)) > 1e-8:
        raise ValueError("Ritz orthogonality failed")
    return -e - shift, G, U, int(np.sum(x > cut))


def select(frame, ops):
    """The two leading Ritz vectors in the span of ``frame``.

    Only the overlap and the linear moment are needed, so the selection is cheap even for
    an enlarged three-state frame.  Returns the Ritz coefficients (leading state first)
    and the two lowest eigenvalues of ``-H_s``.
    """
    S = gram(frame)
    H = gram(frame, ops.shifted, channels=ops.linear)
    x, v = eigh(S)
    keep = x > max(1e-12, 1e-11 * x[-1])
    if np.count_nonzero(keep) < 2:
        raise ValueError("fewer than two independent states in the selection space")
    W = v[:, keep] / np.sqrt(x[keep])
    e, c = eigh(sym(W.T @ H @ W))
    C = W @ c[:, -1:-3:-1]
    e, c = eigh(sym(C.T @ H @ C), sym(C.T @ S @ C))
    return C @ c[:, ::-1], (-e - ops.shift)[::-1]


def combine(a, b):
    """Direct sum of two frames: the targets of ``a`` and of ``b`` share one chain."""
    out = []
    for j, (x, y) in enumerate(zip(a, b)):
        if j == len(a) - 1:
            out.append(torch.cat((x, y), dim=0))
        else:
            out.append(
                torch.stack([torch.block_diag(x[:, p, :], y[:, p, :]) for p in (0, 1)], dim=1)
            )
    return out


def project(frame, C, device):
    """Mix the targets of ``frame`` with the coefficients ``C`` (new state index first)."""
    first = tensor(C.T, device) @ frame[0].reshape(C.shape[0], -1)
    return [first.reshape(C.shape[1], 2, -1), *frame[1:]]


def measure(frame, ops, volume, nmax=4):
    """Ritz values, full residuals, low-occupation weights and activity of a coupler.

    ``volume`` is the number of lattice sites used to normalize per-site quantities.
    ``low`` is the weight on configurations with at most ``nmax`` occupied chain sites.
    ``jump_per_site`` is the expectation of the weighted jump part ``exp(-s) T`` divided
    by ``volume``; ``activity_per_site`` is the same quantity and gives ``-d theta/d s``
    for an exact eigenstate.  Both are listed only when the field has a jump operator.
    """
    S, H, HH = ops.moments(frame)
    E, G, C, rank = solve((S, H, HH), ops.shift)
    theta = -E
    P = low_gram(frame, nmax)
    row = dict(
        theta=theta.tolist(),
        ritz_gap=float(theta[0] - theta[1]),
        residual=np.sqrt(np.maximum(0.0, np.diag(G))).tolist(),
        low=np.diag(C.T @ P @ C).tolist(),
        rank=rank,
    )
    if ops.jumps is not None:
        jump = np.diag(C.T @ gram(frame, ops.jumps_mpo, channels=ops.jumps) @ C)
        row["jump_per_site"] = (jump / volume).tolist()
        row["activity_per_site"] = (jump / volume).tolist()
        row["escape_per_site"] = ((jump - theta) / volume).tolist()
    return row, C, (S, H, HH, P)
