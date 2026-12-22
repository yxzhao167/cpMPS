"""L=8 interlaced-layer strip overlap kernel with block caching.

Provenance: trimmed from the L=8 spectral-count experiment. Only the overlaps()
entry used by spectrum.overlap is retained; the archived pilot driver needed
per-strip eigenvector data files that are not part of this repository.
"""
import numpy as np


def mat(frame):
    return np.ascontiguousarray(frame.reshape(len(frame), 256, -1).transpose(0, 2, 1))


def overlaps(A, B):
    ea, ia, ma = A
    eb, ib, mb = B
    aa = [mat(v) for v in ma]
    bb = [mb[0], *[mat(v) for v in mb[1:-1]], mb[-1]]
    lx, li = np.unique(ib[:, :2], axis=0, return_inverse=True)
    rx, ri = np.unique(ib[:, 3:], axis=0, return_inverse=True)
    la, lidx = np.unique(ia[:, :2], axis=0, return_inverse=True)
    ra, ridx = np.unique(ia[:, 2:], axis=0, return_inverse=True)

    def left(a):
        x = bb[0] @ a
        return np.stack([x[i] @ bb[1][j] for i, j in lx])

    def right(a):
        x = bb[4] @ a.T
        return np.stack([bb[3][i] @ x[j] for i, j in rx])

    x0 = [left(a) for a in aa[0]]
    x4 = [right(a) for a in aa[3]]
    lts = [x0[i] @ aa[1][j] for i, j in la]
    rts = [x4[j] @ aa[2][i].T for i, j in ra]
    O = np.empty((len(ia), len(ib)))
    for mid, M in enumerate(bb[2]):
        loc = np.where(ib[:, 2] == mid)[0]
        ll, il = np.unique(li[loc], return_inverse=True)
        rr, ir = np.unique(ri[loc], return_inverse=True)
        if not len(loc):
            continue
        lmat = [(x[ll] @ M) for x in lts]
        rmat = [x[rr] for x in rts]
        for i, (j, k) in enumerate(zip(lidx, ridx)):
            if len(ll) * len(rr) < len(loc) * 4:
                O[i, loc] = (lmat[j] @ rmat[k].T)[il, ir]
            else:
                O[i, loc] = np.einsum("ij,ij->i", lmat[j][il], rmat[k][ir])
    err = 0.0
    rng = np.random.default_rng(291105)
    for i, j in [(0, 0)] + [(rng.integers(len(ia)), rng.integers(len(ib))) for _ in range(64)]:
        row = bb[0][ib[j, 0]]
        for t in range(4):
            row = row @ aa[t][ia[i, t]] @ bb[t + 1][ib[j, t + 1]]
        err = max(err, abs(row - O[i, j]))
    if not err < 1e-12:
        raise ArithmeticError("strip overlap cross-check failed")
    return O, err
