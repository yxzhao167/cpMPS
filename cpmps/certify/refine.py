"""Paired residual enrichment of a coupler.

The two Ritz states of a coupler are improved together: each contributes the direction
``(H_s + E_i) psi_i``, made exactly right-orthogonal to the chain, compressed to a bounded
bond dimension and added to the basis.  The enlarged state keeps the original coupler as a
subspace, so its Ritz values can only improve.  Whether the enlarged state is better is
decided by the certified fidelity bound, not by the energy alone.
"""
import numpy as np
import torch

from ..contractions import channel, gram, tensor
from ..mps import svd
from ..ritz import solve

GRAM_PAD = 2e-12


def action(t, w):
    """Apply one operator tensor ``(a, 2, 2, b)`` to a site tensor ``(l, 2, r)``."""
    a, _, _, b = w.shape
    l, _, r = t.shape
    return torch.einsum("aijb,ljr->alibr", w, t).reshape(a * l, 2, b * r)


def truncate(t, cap):
    u, sv, vh = svd(t)
    k = min(cap, len(sv))
    return u[:, :k].contiguous(), sv[:k, None] * vh[:k]


def residual_directions(frame, ops, E, G, C, bond):
    """Up to two normalized out-of-space directions, one per Ritz state."""
    d = frame[0].device
    old_n = frame[0].shape[0]
    first = tensor(C.T, d) @ frame[0].reshape(old_n, -1)
    first = first.reshape(2, 2, -1)
    sites = ops.sweep
    # Common exact right QR of the operator applied along the chain.
    right = [None] * len(frame)
    factor = None
    for j in range(len(frame) - 1, 0, -1):
        t = action(frame[j], sites[j])
        if factor is not None:
            t = t @ factor
        q, r = torch.linalg.qr(t.reshape(len(t), -1).T, mode="reduced")
        right[j] = q.T.reshape(-1, 2, t.shape[-1]).contiguous()
        factor = r.T.contiguous()
    candidates = []
    for i in range(2):
        # Move the Ritz value into the terminating channel of the first site.
        w = sites[0].clone()
        w[0, :, :, 1] += E[i] * torch.eye(2, device=d, dtype=torch.float64)
        v = list(right)
        v[0] = action(first[i : i + 1], w) @ factor
        norm = torch.linalg.vector_norm(v[0]).item()
        if abs(norm**2 - G[i, i]) > 2 * GRAM_PAD:
            raise ValueError("the direct residual disagrees with the full second moment")
        if norm < 1e-12:
            continue
        v[0] = v[0] / norm
        for j in range(len(v) - 1):
            t = v[j]
            u, remainder = truncate(t.reshape(-1, t.shape[-1]), bond)
            v[j] = u.reshape(t.shape[0], 2, -1)
            v[j + 1] = (remainder @ v[j + 1].reshape(v[j + 1].shape[0], -1)).reshape(
                len(remainder), 2, -1
            )
        norm = torch.linalg.vector_norm(v[-1]).item()
        if norm >= 1e-10:
            v[-1] = v[-1] / norm
            candidates.append(v)
    if not candidates:
        raise ValueError("no resolvable residual direction")
    return candidates


def enrich(frame, ops, bond=None):
    """Paired residual enrichment of ``frame``.

    Returns the enlarged frame, its moments ``(S, H, HH)``, the Ritz coefficients of the
    new coupler inside the enlarged basis and the number of original columns.  ``bond``
    bounds the bond dimension of each added direction; by default it is twice the largest
    bond of the input.
    """
    S, H, HH = ops.moments(frame)
    E, G, C, rank = solve((S, H, HH), ops.shift)
    if bond is None:
        bond = 2 * max(t.shape[2] for t in frame)
    old_n = frame[0].shape[0]
    candidates = residual_directions(frame, ops, E, G, C, bond)
    frames = [frame, *candidates]
    joined = []
    for j in range(len(frame)):
        parts = [v[j] for v in frames]
        if j == len(frame) - 1:
            joined.append(torch.cat(parts))
        else:
            joined.append(
                torch.stack([torch.block_diag(*(v[:, i, :] for v in parts)) for i in (0, 1)], dim=1)
            )
    # The chain is a direct sum: contract each pair of frames before joining the bonds,
    # which avoids extensive products with zero blocks in the squared operator.
    cuts = np.cumsum([0] + [v[0].shape[0] for v in frames])

    def blocks(operator=None, square=False):
        matrix = np.empty((cuts[-1], cuts[-1]))
        for i, bra in enumerate(frames):
            rows = slice(cuts[i], cuts[i + 1])
            for j in range(i + 1):
                columns = slice(cuts[j], cuts[j + 1])
                value = gram(bra, operator, square, None if i == j else frames[j])
                matrix[rows, columns] = value
                matrix[columns, rows] = value.T
        return matrix

    S2, H2, HH2 = blocks(), blocks(ops.shifted), blocks(ops.shifted, True)
    for old, new in zip((S, H, HH), (S2, H2, HH2)):
        if np.max(abs(old - new[:old_n, :old_n])) > 2e-12:
            raise ValueError("the moments of the retained basis changed")
    _, _, coefficients, newrank = solve((S2, H2, HH2), ops.shift)
    if newrank <= rank:
        raise ValueError("the enlarged basis has no independent direction")
    return joined, (S2, H2, HH2), coefficients, old_n
