"""Spectral clipping of two strip layers; small Gram matrix counts all low modes."""
import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh

from .strips import combos


def cut(layer, lim):
    es = [x["e"] for x in layer]
    e, ids = combos(es, lim)
    mats = [x["U"][:, : i + 1] for x, i in zip(layer, ids.max(axis=0))]
    return e, ids, mats


def explicit(L, ids, views):
    def vec(a):
        v = np.ones(1)
        for i, M in zip(a, views):
            v = np.kron(M[:, i], v)
        return v

    return np.array([vec(a) for a in ids])


def overlap(L, A, B):
    ea, ia, MA = A
    eb, ib, MB = B
    if L == 3:
        return explicit(L, ia, MA) @ explicit(L, ib, MB).T
    d = 2**L

    def pair(M, first):
        return np.ascontiguousarray(M.T.reshape(-1, d, first).transpose(0, 2, 1))

    A0 = pair(MA[0], d // 2)
    B1 = pair(MB[1], d)
    if L == 4:
        A2 = pair(MA[1], d)
        return np.array(
            [
                np.einsum(
                    "bi,bi->b",
                    np.einsum("bi,bij->bj", (MB[0].T @ A0[i])[ib[:, 0]], B1[ib[:, 1]]),
                    (MB[2].T @ A2[j].T)[ib[:, 2]],
                )
                for i, j in ia
            ]
        )
    if L != 6:
        raise ValueError("this overlap kernel supports L=3,4,6")
    A1 = pair(MA[1], d)
    A2 = pair(MA[2], d)
    B2 = pair(MB[2], d)
    # Cache distinct left and right two-strip combinations across columns.
    ix, jx = np.unique(ib[:, :2], axis=0, return_inverse=True)
    iy, jy = np.unique(ib[:, 2:], axis=0, return_inverse=True)
    left = np.array([np.einsum("bi,bij->bj", (MB[0].T @ a)[ix[:, 0]], B1[ix[:, 1]]) for a in A0])
    right = np.array([np.einsum("bij,bj->bi", B2[iy[:, 0]], (MB[3].T @ a.T)[iy[:, 1]]) for a in A2])
    O = np.empty((len(ia), len(ib)))
    for i, (j, k, l) in enumerate(ia):
        O[i] = np.einsum("ij,ij->i", (left[j] @ A1[k])[jx], right[l][jy])
    return O


def restricted_eigs(ea, eb, O, a, b):
    # Top three eigenvalues of deficit Gram; all other eigenvalues are zero
    # in the original full space apart from the explicitly retained deficits.
    wa = a - ea
    wb = b - eb
    C = O * np.sqrt(wa[:, None] * wb[None, :])
    n = len(wa)

    def mv(v):
        return np.r_[wa * v[:n] + C @ v[n:], wb * v[n:] + C.T @ v[:n]]

    lin = LinearOperator((len(wa) + len(wb),) * 2, matvec=mv)
    ev, V = eigsh(
        lin, k=3, which="LA", tol=2e-13, v0=np.random.default_rng(7589).normal(size=lin.shape[0])
    )
    return a + b - ev[::-1], max(np.linalg.norm(mv(v) - e * v) for e, v in zip(ev, V.T))
