"""Independent lower bound on the third level of the open, pinned two-dimensional FA model.

The lattice is covered by two interlaced families of row strips.  A clipping argument turns the
low spectrum of each layer into a counting problem, and an inertia count with explicit
rounding budgets certifies how many levels of the full operator lie below a threshold.
The certified number is a lower bound for the third lowest eigenvalue of ``-H_s``; together
with the residual Gram matrix of a coupler it bounds the error of its principal state.
"""
from fractions import Fraction
from math import factorial
import json
import os
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh

from ..ritz import sym
from . import count, layers, strips

PHYSICS = "FA-additive,c=1/2,open,top-left=1,row-major"


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def read(path):
    return json.loads(Path(path).read_text())


UROUND = 2.0**-53


def gamma(n):
    if n * UROUND >= 0.01:
        raise Limit("roundoff budget exhausted")
    return n * UROUND / (1 - n * UROUND)


class Limit(Exception):
    pass


def bytes_check(n, cap, stage):
    if n > cap:
        raise Limit(f"{stage} needs an estimated {n/2**20:.0f} MiB (budget {cap/2**20:.0f} MiB)")


def geometry(L):
    return dict(
        strip_dimension=2 ** (2 * L),
        half_strip_dimension=2 ** (2 * ((L + 1) // 2)),
        directed_terms=4 * L * (L - 1) - 2,
        local_32_mode_start_mib=round(8 * 2 ** (2 * L) * (176 + 10 * L) / 2**20),
    )


def rectangle(L, y, ny, x, nx, Z):
    # Exact dyadic coefficients on each directed FA flip, matching the full Hamiltonian.
    from scipy.sparse import coo_matrix

    coords = [(j, i) for j in range(y, y + ny) for i in range(x, x + nx)]
    free = [a for a in coords if a != (0, 0)]
    bit = {site: i for i, site in enumerate(free)}
    ids = np.arange(1 << len(bit), dtype=np.int64)
    D = np.zeros(len(ids))
    rows = []
    cols = []
    vals = []
    for (j, i), p in bit.items():
        weight = np.zeros(len(ids))
        for h, k in ((j + 1, i), (j - 1, i), (j, i - 1), (j, i + 1)):
            if (h, k) in coords:
                weight += (0.5 if j != h else 0.25) * (
                    1 if (h, k) == (0, 0) else (ids >> bit[h, k]) & 1
                )
        D += weight
        rows.append(ids)
        cols.append(ids ^ (1 << p))
        vals.append(-Z * weight)
    rows.append(ids)
    cols.append(ids)
    vals.append(D)
    M = coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(len(ids), len(ids)),
    ).tocsr()
    M.eliminate_zeros()
    return M, free


def checks(h, e, v):
    n, k = v.shape
    hn = float(abs(h).sum(axis=1).max())
    en = max(abs(e))
    gr = 1.01 * np.linalg.norm(v.T @ v - np.eye(k)) + gamma(n + 4) * 2 * k + 1e-14
    rr = (
        1.01 * np.linalg.norm(h @ v - v * e)
        + gamma(2 * n.bit_length() + 8) * (1 + hn + en) * np.sqrt(2 * k)
        + 1e-14
    )
    return gr, rr, hn + en


def full(h, cap):
    n = h.shape[0]
    bytes_check(72 * n * n, cap, "complete local spectrum")
    e, V = eigh(h.toarray(order="F"), driver="evd", overwrite_a=True, check_finite=False)
    g, r, norm = checks(h, e, V)
    if g >= 0.01:
        raise Limit("local eigenframe accuracy")
    return e, V, 2 * g, r + 2 * g * norm


def sparse_strip(L, y, Z, tau, h, sites, cap):
    # Explicitly split off the isolated vacuum sector on an unpinned strip.
    n = h.shape[0]
    k = 32
    blank = y != 0
    tr = h[1:, 1:] if blank else h
    while True:
        bytes_check(8 * n * (5 * k + 10 * L + 16), cap, "sparse strip modes")
        e, V = eigsh(
            tr,
            k=k,
            which="SA",
            tol=2e-12,
            ncv=2 * k + 8,
            v0=np.random.default_rng(718).normal(size=tr.shape[0]),
        )
        if e[-1] > tau + 1e-5:
            break
        k *= 2
        if 2 * k + 8 >= tr.shape[0]:
            raise Limit("sparse strip spectrum exhausted")
    keep = e < tau
    e = e[keep]
    V = V[:, keep]
    if blank:
        e = np.r_[0.0, e]
        VV = np.zeros((n, len(e)))
        VV[0, 0] = 1
        VV[1:, 1:] = V
        V = VV
    split = L // 2
    pool = []
    for x, nx in ((0, split), (split, L - split)):
        dim = 1 << (2 * nx - int(y == 0 and x == 0))
        bytes_check(72 * dim**2, cap, "complete half-strip spectrum")
        small, subsites = rectangle(L, y, 2, x, nx, Z)
        ee, vv, frame, err = full(small, cap)
        pool.append((ee, vv, subsites, frame, err))
    floor = 0.1
    el, vl, cl, fl, er1 = pool[0]
    er, vr, cr, fr, er2 = pool[1]
    ii, jj = np.where(el[:, None] + er < tau + floor)
    m = len(ii)
    w = tau + floor - el[ii] - er[jj]
    bytes_check(8 * n * (5 * m + len(e) + 10 * L + 130), cap, "independent local inertia")
    ids = np.arange(n)

    def remap(coords):
        return sum(((ids >> sites.index(a)) & 1) << j for j, a in enumerate(coords))

    P = vl[remap(cl)[:, None], ii] * vr[remap(cr)[:, None], jj]
    wn = max(w)
    pn = np.sqrt(2 * m)
    actual_floor = floor - er1 - er2 - 4 * (fl + fr + gamma(4) * pn) * wn - 1e-9
    if actual_floor < floor / 2:
        raise Limit("half-strip lower bound too loose")
    U = P * np.sqrt(w)
    J = np.empty((m, m))
    res2 = x2 = 0.0

    def op(X):
        return h @ X - tau * X + P @ (w[:, None] * (P.T @ X))

    for i in range(0, m, 8):
        sl = slice(i, min(i + 8, m))
        b = np.ascontiguousarray(U[:, sl])
        x = np.zeros_like(b)
        r = b.copy()
        d = r.copy()
        for it in range(230):
            rr = np.sum(r * r, axis=0)
            if max(rr) < 1e-13:
                break
            v = op(d)
            a = np.divide(rr, np.sum(d * v, axis=0), out=np.zeros_like(rr), where=rr > 1e-20)
            x += a * d
            r -= a * v
            rr2 = np.sum(r * r, axis=0)
            d = r + d * np.divide(rr2, rr, out=np.zeros_like(rr), where=rr > 1e-20)
        x2 += np.sum(x * x)
        res2 += np.linalg.norm(b - op(x)) ** 2
        J[:, sl] = U.T @ x
    gn = gamma(n + m + 32)
    xn = 1.01 * np.sqrt(x2)
    matpad = 6 * gn * (1 + wn * pn * pn) * xn + 2e-9
    guard = (
        (1.01 * np.sqrt(res2) + matpad) * 1.01 * np.sqrt(wn) / actual_floor
        + 6 * gn * (1 + pn * np.sqrt(wn) * xn)
        + 5e-6
    )
    jj = eigh(np.eye(m) - sym(J), eigvals_only=True)
    if min(abs(jj)) <= guard or sum(jj < 0) != len(e):
        raise Limit("local mode count unresolved, including vacuum sector")
    gr, r, norm = checks(h, e, V)
    if tau <= max(e):
        raise Limit("no local separation")
    eta = r / (tau - max(e))
    dist = eta + 2 * (gr + eta * eta)
    return e, V, dist, r + norm * dist


def product(layer, cut, maxrank):
    energies = []
    ids = []

    def visit(prefix, total):
        if len(prefix) == len(layer):
            if len(ids) >= maxrank:
                raise Limit("strip product rank budget")
            energies.append(total)
            ids.append(tuple(prefix))
            return
        for j, e in enumerate(layer[len(prefix)][0]):
            if e + total >= cut:
                break
            visit(prefix + [j], total + e)

    visit([], 0.0)
    return np.array(energies), np.asarray(ids, dtype=int)


def overlap(L, A, B, ia, ib):
    # A and B alternate along an open chain of row indices, including odd lattice sizes.
    rowdim = 2**L

    def vectors(layer, ids):
        matrices = []
        for (e, V, g, err), indices in zip(layer, ids.T):
            dim = V.shape[0]
            two = dim >= rowdim * rowdim // 2
            shape = (rowdim, dim // rowdim) if two else (dim,)
            arr = V[:, : 1 + max(indices)].T.reshape((-1, *shape))
            matrices.append(arr.swapaxes(1, 2) if two else arr)
        return matrices

    ma = vectors(A, ia)
    mb = vectors(B, ib)
    # Reuse the tested optimized kernels for their supported shapes.
    if L in (3, 4, 6):
        conv = lambda layer, ids: (
            None,
            ids,
            [v[:, : 1 + max(col)] for (_, v, _, _), col in zip(layer, ids.T)],
        )
        return count.overlap(L, conv(A, ia), conv(B, ib))
    if L == 8:
        mk = lambda layer, ids: (
            np.zeros(len(ids)),
            ids,
            [v[:, : 1 + max(col)].T for (_, v, _, _), col in zip(layer, ids.T)],
        )
        return layers.overlaps(mk(A, ia), mk(B, ib))[0]
    out = np.empty((len(ia), len(ib)))
    for i, ar in enumerate(ia):
        for j, br in enumerate(ib):
            v = mb[0][br[0]]
            for k, index in enumerate(ar):
                v = v @ ma[k][index]
                if k + 1 < len(br):
                    v = v @ mb[k + 1][br[k + 1]]
            out[i, j] = v
    return out


def build(L, field, cut, cap, dest):
    # Full-space lower operator in the physical energy convention. Derivation follows the archived count.
    Z = round(np.exp(-field) * 2**36) / 2**36
    groups = strips.groups(L)
    lib = {}
    layers = []
    localcache = dest.parent / f"local_{float(field).hex()}"
    localcache.mkdir(parents=True, exist_ok=True)
    for gs in groups:
        for g in gs:
            n = 1 << (L * len(g) - int(0 in g))
            if 72 * n * n > min(cap, 512 * 2**20) and len(g) > 1:
                bytes_check(8 * n * (176 + 10 * L), cap, "sparse strip starting workspace")
            elif len(g) == 1:
                bytes_check(72 * n * n, cap, "one-row spectrum")
    tau = cut + 0.0125
    for gs in groups:
        layer = []
        for g in gs:
            key = (len(g), 0 in g)
            if key not in lib:
                n = 1 << (L * len(g) - int(0 in g))
                bytes_check(8 * n * (10 * L + 25), cap, "strip assembly")
                stamp = f"{len(g)}_{int(0 in g)}"
                compatible = sorted(localcache.glob(f"{stamp}_*.npz"))
                for saved in compatible:
                    with np.load(saved) as z:
                        if int(z["L"]) == L and float(z["s"]) == field and float(z["tau"]) >= tau:
                            e = z["E"]
                            keep = e < tau
                            lib[key] = (
                                e[keep],
                                z["V"][:, keep],
                                float(z["distance"]),
                                float(z["error"]),
                            )
                            break
                if key in lib:
                    layer.append(lib[key])
                    continue
                h, sites = rectangle(L, g[0], len(g), 0, L, Z)
                if 72 * n * n <= min(cap, 512 * 2**20) or len(g) == 1:
                    e, V, d, err = full(h, cap)
                    save_tau = max(tau, 1.0)
                    sel = e < save_tau
                    lib[key] = (e[sel], V[:, sel].copy(), d, err)
                else:
                    save_tau = tau
                    lib[key] = sparse_strip(L, g[0], Z, tau, h, sites, cap)
                e, V, d, err = lib[key]
                target = localcache / f"{stamp}_{save_tau.hex()}.npz"
                tmp = target.with_name(target.name + f".{os.getpid()}.npz")
                np.savez(tmp, L=L, s=field, tau=save_tau, E=e, V=V, distance=d, error=err)
                os.replace(tmp, target)
                keep = e < tau
                lib[key] = (e[keep], V[:, keep], d, err)
            layer.append(lib[key])
        layers.append(layer)
    # K is PSD. Truncate tiny negative computed local energies to zero at their measured cost.
    layers = [
        [(np.maximum(0, e), V, d, err + max(0.0, -min(e))) for e, V, d, err in lay]
        for lay in layers
    ]
    rankcap = max(3, min(150000, cap // (256 * L)))
    ea, ia = product(layers[0], cut, rankcap)
    eb, ib = product(layers[1], cut, rankcap)
    if min(len(ea), len(eb)) < 3:
        raise Limit("fewer than three deficit modes in this clip")
    budget = 8 * (8 * len(ea) * len(eb) + 12 * min(len(ea), len(eb)) ** 2)
    bytes_check(budget, cap, "global strip overlap and inertia")
    O = overlap(L, *layers, ia, ib)
    if len(ea) > len(eb):
        ea, eb, O = eb, ea, O.T
    ev, _ = count.restricted_eigs(ea, eb, O, cut, cut)
    upper = min(ev[2], cut + min(eb))
    margin = 0.0002
    tau3 = upper - margin
    da = cut - ea
    db = cut - eb
    x = 2 * cut - tau3
    den = x - db
    if min(den) <= 0:
        raise Limit("Schur denominator")
    C = O * np.sqrt(da[:, None] * (db / den)[None, :])
    J = np.diag(x - da) - C @ C.T
    le, V = eigh(sym(J), subset_by_index=[0, 2])
    if le[2] <= 0:
        raise Limit("third level not separated at this clip")
    guard = min(0.0003, 0.4 * le[2])
    amp = 2 + abs(le[0])
    JJ = sym(J) + (V[:, :2] * amp) @ V[:, :2].T - guard * np.eye(len(ea))
    LL = np.linalg.cholesky(JJ)
    numerical = (
        1.01 * np.linalg.norm(JJ - LL @ LL.T)
        + 5 * gamma(len(ea) + 8) * (1 + np.sum(LL * LL))
        + 12 * gamma(len(eb) + 16) * (1 + np.sum(C * C)) * (1 + abs(x) / min(den))
        + 1e-10
    )
    if numerical >= guard:
        raise Limit("global inertia roundoff unresolved")
    local = sum(p[3] for lay in layers for p in lay)
    frame = sum(p[2] for lay in layers for p in lay)
    ov = (4 * frame + np.sqrt(float(len(ea)) * len(eb)) * 4 * (L + 2) * gamma(2**L + 12)) * max(
        1.0, cut
    )
    sf = Fraction(str(field))
    poly = sum((-sf) ** j / factorial(j) for j in range(15))
    drift = (2 * L * (L - 1) - 1) * float(
        abs(poly - Fraction(*Z.as_integer_ratio())) + sf**15 / factorial(15)
    )
    pad = max(0.0001, 2 * (local + ov + drift + 1e-10))
    data = dict(
        method="strip-inertia-v1",
        physics=PHYSICS,
        L=L,
        s=field,
        E3_lower=tau3 - pad,
        clip=cut,
        rank=[len(ea), len(eb)],
        inertia_margin=guard,
        arithmetic_error=numerical,
        operator_pad=pad,
    )
    write_json(dest, data)
    return data
