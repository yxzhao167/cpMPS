"""Equal-weight coupler, two-site DMRG for shared matrix product states.

A *frame* is a list of tensors ``[first, t1, ..., t(n-1)]``.  The first tensor has shape
``(k, 2, D)``: ``k`` is the number of target states carried by the chain, 2 is the physical
dimension and ``D`` the bond to the right.  Every later tensor has shape ``(D, 2, D')`` and
is shared by all targets; the last bond has dimension one.  With ``k = 2`` the two highest
Ritz states of a symmetric operator are optimized together with equal weight.

The local two-site problem is solved with a block Davidson iteration that keeps every
incoming vector, including a near-degenerate partner, so the two columns cannot collapse
onto the same state.  All arithmetic is in double precision.  CUDA and CPU follow the same
code path; the accuracy oriented cuSOLVER driver is only available on CUDA.
"""
import numpy as np
import torch

from .contractions import tensor


def svd(matrix):
    """Economy SVD; uses the accuracy oriented cuSOLVER driver when on CUDA."""
    if matrix.is_cuda:
        return torch.linalg.svd(matrix, full_matrices=False, driver="gesvd")
    return torch.linalg.svd(matrix, full_matrices=False)


def side(env, w, left):
    """Environment of one site. ``w`` is an (a, 2, 2, b) operator tensor."""
    if left:
        v = torch.einsum("iuvj,iac->jaucv", w, env)
    else:
        v = torch.einsum("iuvj,jac->iuavc", w, env)
    return v.reshape(v.shape[0], 2 * env.shape[1], 2 * env.shape[2])


def absorb(env, w, t, left):
    """Contract a site with tensor ``t`` into the environment ``env``."""
    h = side(env, w, left)
    q = t.reshape(-1, t.shape[-1]) if left else t.reshape(t.shape[0], -1).T
    return q.T @ h @ q


def local(A, B, x):
    """Two highest eigenpairs of the effective two-site Hamiltonian ``A x B``.

    ``x`` has shape ``(2*l, 2*r, k)`` and carries the incoming ``k`` vectors.  Returns the
    new vectors in descending eigenvalue order and the largest residual norm.
    """
    l, r, k = x.shape
    n = l * r

    def apply(q):
        return torch.stack(
            [((A @ v.reshape(l, r)) @ B.transpose(1, 2)).sum(dim=0).reshape(-1) for v in q.T], dim=1
        )

    if n <= 45:
        h = torch.einsum("aij,akl->ikjl", A, B).reshape(n, n)
        ev, b = torch.linalg.eigh((h + h.T) * 0.5)
        ev = ev[-k:]
        b = b[:, -k:]
        residual = torch.linalg.vector_norm(apply(b) - b * ev, dim=0)
    else:
        diag = (A.diagonal(dim1=1, dim2=2).T @ B.diagonal(dim1=1, dim2=2)).reshape(-1, 1)
        Q = torch.linalg.qr(x.reshape(n, k), mode="reduced")[0]
        Y = apply(Q)
        for it in range(48):
            h = Q.T @ Y
            ev, c = torch.linalg.eigh((h + h.T) * 0.5)
            ev = ev[-k:]
            c = c[:, -k:]
            b = Q @ c
            hb = Y @ c
            res = hb - b * ev
            residual = torch.linalg.vector_norm(res, dim=0)
            if residual.max().item() < 2e-9 or it == 47:
                break
            take = residual > 3e-10
            dv = res[:, take] / (ev[take] - diag).clamp_min(0.05)
            if Q.shape[1] + k > 32:
                Q = b.contiguous()
                Y = hb.contiguous()
            for _ in range(2):
                dv = dv - Q @ (Q.T @ dv)
            u, sv, _ = svd(dv)
            u = u[:, sv > 1e-11]
            if u.shape[1] == 0:
                break
            Q = torch.cat((Q, u), dim=1)
            Y = torch.cat((Y, apply(u)), dim=1)
    return b.flip([1]).reshape(l, r, k), residual.max().item()


def initial(n, bond, seed, device):
    """Random right-canonical frame with ``n`` sites and two columns.

    The random draws are fixed by ``seed``, so the same arguments always give the same
    start.  Physical starting states are built in :mod:`cpmps.states`.
    """
    rng = np.random.default_rng(seed)
    ts = [None] * n
    r = 1
    for j in range(n - 1, 0, -1):
        b = min(bond, 2 * r, max(4, 2 ** min(j, 6)))
        x = rng.normal(size=(2 * r, b))
        x[:, 0] = 0
        x[0, 0] = 1
        if b >= 2:
            x[:, 1] = 0
            x[1, 1] = 1
            if r >= 2:
                x[1, 1] = x[r + 1, 1] = 1 / np.sqrt(2)
            else:
                x[:, 1] = 1
        q = torch.linalg.qr(tensor(x, device), mode="reduced")[0]
        ts[j] = q.T.reshape(b, 2, r).contiguous()
        r = b
    ts[0] = tensor(rng.normal(size=(1, 2, r, 2))[0].transpose(2, 0, 1).copy(), device)
    return ts


def sweep(frame, w, bond, solver=local):
    """One full left-right-left round trip. Returns the new frame and the local residual.

    ``w`` is the list of operator tensors, one per site.  ``solver`` replaces the local
    eigenvalue solver; a non-Hermitian generator supplies its own.
    """
    if bond < 2 or len(frame) < 2 or len(frame) != len(w):
        raise ValueError("require bond >= 2 and matching chains of at least two sites")
    ts = list(frame)
    T = ts[0].permute(1, 2, 0)[None]
    n = len(ts)
    bound = T.new_ones((1, 1, 1))
    left = [None] * (n + 1)
    right = [None] * (n + 1)
    left[0] = right[n] = bound
    for j in range(n - 1, 0, -1):
        # Recanonicalize supplied inputs (including saved checkpoints).
        t = ts[j]
        q, r = torch.linalg.qr(t.reshape(t.shape[0], -1).T, mode="reduced")
        ts[j] = q.T.reshape(-1, 2, t.shape[2]).contiguous()
        if j > 1:
            ts[j - 1] = ts[j - 1] @ r.T
        else:
            T = torch.einsum("aibk,bc->aick", T, r.T)
        right[j] = absorb(right[j + 1], w[j], ts[j], False)
    max_local = 0.0
    for forward in (True, False):
        for j in range(n - 1) if forward else range(n - 2, -1, -1):
            x = (
                torch.einsum("aibk,bjc->aijck", T, ts[j + 1])
                if forward
                else torch.einsum("aib,bjck->aijck", ts[j], T)
            )
            l, _, _, r, k = x.shape
            u, rn = solver(
                side(left[j], w[j], True),
                side(right[j + 2], w[j + 1], False),
                x.reshape(2 * l, 2 * r, k),
            )
            max_local = max(max_local, rn)
            if forward:
                m = u.reshape(2 * l, 2 * r * k)
                q = svd(m)[0][:, :bond].contiguous()
                ts[j] = q.reshape(l, 2, -1)
                T = (q.T @ m).reshape(-1, 2, r, k)
                left[j + 1] = absorb(left[j], w[j], ts[j], True)
            else:
                m = u.permute(0, 2, 1).reshape(2 * l * k, 2 * r)
                q = svd(m)[2][:bond].contiguous()
                ts[j + 1] = q.reshape(-1, 2, r)
                T = (m @ q.T).reshape(l, 2, k, -1).transpose(2, 3)
                right[j + 1] = absorb(right[j + 2], w[j + 1], ts[j + 1], False)
    return [T[0].permute(2, 0, 1).contiguous(), *ts[1:]], max_local


def wavefunction(frame, coefficients=None):
    """Dense amplitudes of the targets: a tensor of shape (2**n, k).

    Chain site 0 is the least significant bit of the row index, the convention of
    :mod:`cpmps.reference`.  With ``coefficients`` (k x k) the columns are the mixed
    targets ``coefficients.T @ frame``.  Only for small systems.
    """
    if coefficients is None:
        coefficients = torch.eye(frame[0].shape[0], dtype=frame[0].dtype, device=frame[0].device)
    n = len(frame)
    v = (coefficients.T @ frame[0].reshape(frame[0].shape[0], -1)).reshape(
        coefficients.shape[1], 2, -1
    )
    for t in frame[1:]:
        v = torch.einsum("a...b,bjc->a...jc", v, t)
    v = v[..., 0]  # axes: state, site 0, ..., site n-1
    v = v.permute(0, *range(n, 0, -1))  # axes: state, site n-1, ..., site 0
    return v.reshape(v.shape[0], -1).T
