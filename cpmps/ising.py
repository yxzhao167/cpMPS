"""Classical zero-field Ising transfer matrices with shared even and odd targets.

The NumPy implementation stores the two target columns on the right boundary.
Periodic rows in 2D and periodic planes in 3D are propagated by a symmetric
transfer matrix. K is the dimensionless ferromagnetic coupling.
"""
import math
import numpy as np
from scipy.integrate import quad
from scipy.linalg import eigh

KC = math.asinh(1) / 2


def compress(cores, D):
    a = [x.copy() for x in cores]
    for i in reversed(range(1, len(a))):
        l, _, r = a[i].shape
        q, f = np.linalg.qr(a[i].reshape(l, 2 * r).T)
        a[i] = q.T.reshape(-1, 2, r)
        a[i - 1] = a[i - 1] @ f.T
    for i in range(len(a) - 1):
        l, _, r = a[i].shape
        u, s, h = np.linalg.svd(a[i].reshape(l * 2, r), full_matrices=False)
        k = min(D, len(s))
        a[i] = u[:, :k].reshape(l, 2, k)
        a[i + 1] = np.einsum("ab,bsc->asc", s[:k, None] * h[:k], a[i + 1])
    return a


def gate(cores, i, j, h, D):
    # Multiply by 1+h sigma_i sigma_j using a two-channel diagonal MPO.
    blocks = cores.copy()
    spin = np.array([1.0, -1.0])[None, :, None]
    blocks[i] = np.concatenate((cores[i], h * spin * cores[i]), axis=2)
    for k in range(i + 1, j):
        a = cores[k]
        out = np.zeros((2 * a.shape[0], 2, 2 * a.shape[2]))
        out[: a.shape[0], :, : a.shape[2]] = a
        out[a.shape[0] :, :, a.shape[2] :] = a
        blocks[k] = out
    blocks[j] = np.concatenate((cores[j], spin * cores[j]), axis=0)
    return compress(blocks, D)


def gram(a, b):
    g = np.ones((1, 1))
    for u, v in zip(a, b):
        g = sum(u[:, s].T @ g @ v[:, s] for s in (0, 1))
    return g


def initial(n):
    core = np.zeros((2, 2, 2))
    core[0, 0, 0] = core[1, 1, 1] = 1
    a = [core.copy() for _ in range(n)]
    a[0] = core.sum(axis=0, keepdims=True)
    a[-1] = a[-1] @ np.array([[1, 1], [1, -1]]) / math.sqrt(2)
    return a


def parity_project(a, signs=(1, -1)):
    # P_even on the first column and P_odd on the second, exact in the MPS algebra.
    out = [np.concatenate((a[0], a[0][:, ::-1]), axis=2) / 2]
    for c in a[1:-1]:
        l, _, r = c.shape
        v = np.zeros((2 * l, 2, 2 * r))
        v[:l, :, :r] = c
        v[l:, :, r:] = c[:, ::-1]
        out.append(v)
    out.append(np.concatenate((a[-1], a[-1][:, ::-1] * np.asarray(signs)), axis=0))
    return out


def half_row(cores, k, dim, *, seam=1):
    # Diagonal periodic MPO, virtual labels (first spin, most recent spin).
    bond = np.exp(k * np.array([[1.0, -1.0], [-1.0, 1.0]]) / 2)
    result = []
    for i, a in enumerate(cores):
        l, _, r = a.shape
        if i == 0:
            b = np.zeros((l, 2, 4, r))
            for s in range(2):
                b[:, s, 3 * s, :] = a[:, s, :]
            result.append(b.reshape(l, 2, 4 * r))
        elif i == len(cores) - 1:
            b = np.zeros((4, l, 2, r))
            for first, prev, s in np.ndindex(2, 2, 2):
                end = first if seam == 1 else 1 - first
                b[2 * first + prev, :, s, :] = a[:, s, :] * bond[prev, s] * bond[s, end]
            result.append(b.reshape(4 * l, 2, r))
        else:
            b = np.zeros((4, l, 2, 4, r))
            for first, prev, s in np.ndindex(2, 2, 2):
                b[2 * first + prev, :, s, 2 * first + s, :] = a[:, s, :] * bond[prev, s]
            result.append(b.reshape(4 * l, 2, 4 * r))
    return result if dim is None else compress(result, dim)


def train(w, k, dim, *, start=None, steps=140):
    """Optimize even and odd strip states by compressed block power iteration."""
    if w < 2 or not (0 < k < math.inf) or dim < 2 or steps < 1:
        raise ValueError("require width and bond >= 2, K > 0 and steps >= 1")
    a = initial(w) if start is None else start
    v = np.exp(k * np.array([[1.0, -1.0], [-1.0, 1.0]]))
    for step in range(1, steps + 1):
        b = half_row(a, k, dim)
        b = [np.einsum("st,atb->asb", v, x) for x in b]
        b = parity_project(half_row(b, k, dim))
        norms = gram(b, b)
        b[-1] = b[-1] @ np.diag(1 / np.sqrt(np.diag(norms)))
        movement = max(abs(1 - np.diag(gram(a, b))))
        a = b
        if movement < 2e-14:
            break
    return a, step, float(movement)


def audit(cores, k):
    """Independent dense-amplitude check for small strips only (exponential memory)."""
    w = len(cores)
    if w > 20:
        raise ValueError("dense audit is limited to width 20")
    vec = cores[0][0]
    for x in cores[1:]:
        vec = (vec @ x.reshape(x.shape[0], -1)).reshape(-1, x.shape[-1])
    idx = np.arange(2**w)
    spins = 1 - 2 * ((idx[:, None] >> np.arange(w)) & 1)
    half = np.exp(k / 2 * (spins * np.roll(spins, 1, axis=1)).sum(axis=1))
    v = np.exp(k * np.array([[1.0, -1.0], [-1.0, 1.0]]))

    def apply(x):
        y = (half[:, None] * x).reshape([2] * w + [-1])
        for j in range(w):
            y = np.moveaxis(np.tensordot(v, y, axes=(1, j)), 0, j)
        return half[:, None] * y.reshape(len(idx), -1)

    if not np.max(abs(vec.T @ vec - np.eye(2))) < 3e-10:
        raise ArithmeticError("strip states lost orthonormality")
    if not np.max(abs(vec[::-1] - vec * np.array([1, -1]))) < 2e-10:
        raise ArithmeticError("strip parity check failed")
    h = apply(vec)
    lam = np.diag(vec.T @ h)
    source = spins[:, [w // 2]] * vec[:, [0]]
    weight = float((vec[:, 1] @ source[:, 0]) ** 2)
    return dict(
        p=math.log(lam[0]) / w,
        gap=math.log(lam[0] / lam[1]),
        relative_residual=(np.linalg.norm(h - vec * lam, axis=0) / lam).tolist(),
        corr_one_odd=weight * lam[1] / lam[0],
        corr_response=float(source[:, 0] @ apply(source)[:, 0] / lam[0]),
    )


def gamma(q, kx, ky):
    dual = -0.5 * np.log(np.tanh(ky))
    # asinh form remains accurate when q=0 at criticality.
    return 2 * np.arcsinh(
        np.sqrt(np.sinh(dual - kx) ** 2 + np.sinh(2 * dual) * np.sinh(2 * kx) * np.sin(q / 2) ** 2)
    )


def cylinder_logs(w, kx, ky):
    q = 2 * np.pi * np.arange(w) / w
    ns = gamma(q + np.pi / w, kx, ky)
    ramond = gamma(q, kx, ky)
    ramond[0] = 2 * kx + np.log(np.tanh(ky))
    prefactor = w / 2 * math.log(2 * math.sinh(2 * ky))
    return prefactor + ns.sum() / 2, prefactor + ramond.sum() / 2


def bulk_p(k):
    return 0.5 * math.log(2 * math.sinh(2 * k)) + quad(
        lambda q: gamma(q, k, k), 0, math.pi, epsabs=2e-13
    )[0] / (2 * math.pi)


def exact(w, k):
    e, o = cylinder_logs(w, k, k)
    h = 1e-5

    def dz(h):
        return (cylinder_logs(w, k, k + h)[0] - cylinder_logs(w, k, k - h)[0]) / (2 * w * h)

    return dict(
        p_strip=e / w, gap_strip=e - o, p_bulk=bulk_p(k), corr_strip=(4 * dz(h / 2) - dz(h)) / 3
    )


def strip(width, K=KC, bond=16, steps=140):
    """Pressure and inverse correlation length from untruncated MPS contractions.

    The bond cap applies to each half-row compression. The parity projection
    can double the stored dimension. No dense transfer matrix is constructed.
    """
    a, count, move = train(width, K, bond, steps=steps)
    h = half_row(a, K, None)
    v = np.exp([[K, -K], [-K, K]])
    ray = gram(h, [np.einsum("st,atb->asb", v, x) for x in h])
    even, odd = np.diag(ray) / np.diag(gram(a, a))
    if not np.isfinite([even, odd]).all() or min(even, odd) <= 0:
        raise ArithmeticError("unresolved transfer eigenvalues")
    return dict(
        width=width,
        K=K,
        bond=bond,
        steps=count,
        last_overlap_change=move,
        p=math.log(even) / width,
        gap=math.log(even / odd),
        lambda_even=float(even),
        lambda_odd=float(odd),
    )


def face_order(L):
    sites = [(x, y) for y in range(L) for x in (range(L) if y % 2 == 0 else range(L - 1, -1, -1))]
    return sites[::-1]


class Cylinder:
    """3D Ising on an infinite cylinder with periodic L by L cross section."""

    def __init__(self, L, K):
        if L < 3 or not (0 < K < math.inf):
            raise ValueError("require L >= 3 and K > 0")
        self.K = K
        self.L = L
        sites = face_order(L)
        self.edges = sorted(
            tuple(sorted((i, sites.index(xy))))
            for i, (x, y) in enumerate(sites)
            for xy in [((x + 1) % L, y), (x, (y + 1) % L)]
        )
        assert len(set(self.edges)) == 2 * L * L
        self.u = math.tanh(K / 2)
        self.v = np.exp([[K, -K], [-K, K]]) / (2 * math.cosh(K))
        self.offset = math.log(2 * math.cosh(K)) + 4 * math.log(math.cosh(K / 2))

    def half(self, a, D):
        for i, j in self.edges:
            a = gate(a, i, j, self.u, D)
        return a

    def vertical(self, a):
        return [np.einsum("st,atb->asb", self.v, x) for x in a]

    def measure(self, state, D):
        h = self.half(state, D)
        ray = gram(h, self.vertical(h))
        vals = eigh((ray + ray.T) / 2, gram(state, state), eigvals_only=True)[::-1]
        return self.offset + math.log(vals[0]) / self.L**2, math.log(vals[0] / vals[1])

    def train(self, D, budget, *, return_state=False):
        """Return pressure and gap at three contraction caps, plus convergence history."""
        if D < 2 or budget < 1:
            raise ValueError("require bond >= 2 and budget >= 1")
        a = initial(self.L**2)
        history = []

        for it in range(1, budget + 1):
            # Ritz rotation is inexpensive; symmetry makes the two-state transfer diagonal.
            h = self.half(a, D)
            v = self.vertical(h)
            ray = gram(h, v)
            vals = eigh((ray + ray.T) / 2, gram(a, a), eigvals_only=True)
            b = parity_project(self.half(v, D))
            normsq = gram(b, b)
            if not abs(normsq[0, 1]) / np.sqrt(np.prod(np.diag(normsq))) < 1e-5:
                raise ArithmeticError("even and odd cylinder states lost orthogonality")
            b[-1] = b[-1] @ np.diag(1 / np.sqrt(np.diag(normsq)))
            similarity = np.abs(np.diag(gram(a, b)))
            step = float(np.sqrt(2 * np.maximum(0, 1 - similarity)).max())
            history.append(
                dict(step=it, state_move=step, p=self.offset + math.log(vals[-1]) / self.L**2)
            )
            a = b
            if step < 1e-6:
                break
        evaluations = []
        for cap in (2 * D, 3 * D, 4 * D):
            pp, g = self.measure(a, cap)
            evaluations.append(dict(contraction_D=cap, p=pp, gap=g))
        result = dict(
            L=self.L,
            K=self.K,
            gate_D=D,
            trial_D=max(c.shape[0] for c in a),
            history=history,
            evaluations=evaluations,
        )
        return (result, a) if return_state else result
