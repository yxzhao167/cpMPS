"""Biorthogonal coupler DMRG for the non-symmetric generator of the exclusion process.

The right and left principal states are separate chains, and each chain carries two
targets: the leading pair of the local eigenvalue problem.  Keeping the partner prevents
the target from collapsing onto a subleading state and leaves an orthonormal block for
the sweep.  The local problem is solved by a non-Hermitian block iteration, and every
expectation value is formed with the left and the right chain together.
"""
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import eig
from scipy.sparse import bmat, kron

from .. import __version__
from ..contractions import array, channel, channels, csr_channel, device, gram, op_tensor, tensor
from ..io import load_frame, save_frame
from ..mps import sweep, svd
from .model import mpo, transpose

COLUMNS = (
    "x",
    "theta",
    "psi_site",
    "j_x_site",
    "j_y_site",
    "right_res",
    "left_res",
    "overlap",
    "seconds",
)


def orthonormal(x):
    """Orthonormal basis of the columns of a small real matrix."""
    q = torch.linalg.qr(tensor(x, "cpu"), mode="reduced")[0]
    return array(q)


def pair(h):
    """Basis of the leading eigenvector of ``h`` and of the direction that conjugates it.

    When the leading eigenvalue is complex the couplers are the real and the imaginary
    part of its eigenvector; otherwise they are the two leading eigenvectors.
    """
    e, v = eig(h, check_finite=False)
    order = np.argsort(-e.real, kind="stable")
    a = v[:, order[0]]
    a = a * np.exp(-1j * np.angle(a[np.argmax(abs(a))]))
    if abs(e[order[0]].imag) > 1e-7 and np.linalg.norm(a.imag) > 1e-7:
        x = np.column_stack([a.real, a.imag])
    else:
        b = v[:, order[1]]
        b = b * np.exp(-1j * np.angle(b[np.argmax(abs(b))]))
        x = np.column_stack([a.real, b.real])
    return orthonormal(x)


def local(A, B, x):
    """Leading pair of the effective two-site generator ``A x B``.

    ``x`` has shape ``(2*l, 2*r, 2)``.  Returns the two leading eigenvectors as an
    orthonormal block of shape ``(l, r, 2)`` and the largest residual norm.
    """
    l, r, k = x.shape
    if k != 2:
        raise ValueError("the non-symmetric solver carries the leading pair; give it two columns")
    n = l * r
    d = x.device

    def apply(q):
        return torch.stack(
            [((A @ v.reshape(l, r)) @ B.transpose(1, 2)).sum(dim=0).reshape(-1) for v in q.T], dim=1
        )

    if n <= 24:
        h = torch.einsum("aij,akl->ikjl", A, B).reshape(n, n)
        return tensor(pair(array(h)), d).reshape(l, r, 2), 0.0
    diag = (A.diagonal(dim1=1, dim2=2).T @ B.diagonal(dim1=1, dim2=2)).reshape(-1, 1)
    Q = torch.linalg.qr(x.reshape(n, k), mode="reduced")[0]
    Y = apply(Q)
    rn = None
    for it in range(22):
        h = Q.T @ Y
        c = tensor(pair(array(h)), d)
        b = Q @ c
        hb = Y @ c
        hh = c.T @ h @ c
        res = hb - b @ hh
        rn = torch.linalg.vector_norm(res, dim=0)
        if rn.max().item() < 2e-7 or it == 21:
            break
        dv = res / (hh.diagonal() - diag).clamp_min(0.25)
        if Q.shape[1] + 2 >= min(n, 26):
            Q = b.contiguous()
            Y = hb.contiguous()
        for _ in range(2):
            dv = dv - Q @ (Q.T @ dv)
        u, sv, _ = svd(dv)
        u = u[:, sv > 1e-10]
        if u.shape[1] == 0:
            break
        Q = torch.cat([Q, u], 1)
        Y = torch.cat([Y, apply(u)], 1)
    return b.reshape(l, r, 2), rn.max().item()


def initial(n, device, seed=0):
    """Random coupler frame with ``n`` sites.

    One column of every random right tensor is fixed to equal amplitudes of the two
    occupations on the first bond index; the rest is Gaussian.  The draws are fixed by
    ``seed``, so the right and the left chain get different starts with ``seed`` 0 and 1.
    """
    rng = np.random.default_rng(431 + seed)
    ts = [None] * n
    r = 1
    for j in range(n - 1, 0, -1):
        b = min(4, 2 * r, 2 ** min(j + 1, 3))
        a = rng.normal(size=(2 * r, b))
        a[:, 0] = 0
        a[0, 0] = a[r, 0] = 1
        ts[j] = tensor(orthonormal(a).T.reshape(b, 2, r), device)
        r = b
    ts[0] = tensor(rng.normal(size=(2, 2, r)), device)
    return ts


def one(frame, operators, device):
    """Leading Ritz state of a coupler frame: a single-target frame and its Ritz value.

    The Ritz problem of a non-symmetric operator is solved on the span of ``frame`` and
    its leading generalized eigenvector is returned.  ``frame`` is not modified.
    """
    S = gram(frame)
    H = gram(frame, operators, ket=frame)
    e, v = eig(H, S)
    i = int(np.argmax(e.real))
    if abs(e[i].imag) > 1e-7:
        raise ValueError("complex principal Ritz value")
    vec = v[:, i].real
    center = tensor(vec[None, :], device) @ frame[0].reshape(frame[0].shape[0], -1)
    return [center.reshape(1, 2, -1), *frame[1:]], float(e[i].real)


def square_channel(site, device):
    """Operator tensor of the square ``W^T W`` of one non-symmetric MPO site."""
    c = channels(site, False)
    blocks = [
        [sum(kron(c[z, i], c[z, j], format="csr") for z in range(2)) for j in range(2)]
        for i in range(2)
    ]
    mat = bmat(blocks, format="csr")
    mat.eliminate_zeros()
    return csr_channel(mat, device)


def residual(frame, operators, value, device):
    """Relative residual ``||(W - value) psi|| / ||psi||`` of a single-target frame."""
    shifted = list(operators)
    a, b, terms = shifted[0]
    shifted[0] = (a, b, [*terms, (0, 1 if b > 1 else 0, -value * np.eye(2))])
    built = [square_channel(site, device) for site in shifted]
    val = gram(frame, shifted, True, channels=built)[0, 0] / gram(frame)[0, 0]
    if val < -1e-10:
        raise ValueError(f"negative squared residual {val}")
    return float(np.sqrt(max(0.0, val)))


class Tilted:
    """State-independent operators of one field.

    ``right`` and ``left`` are the per-site tensors for the sweeps of the right and the
    left chain.  ``current`` contracts the net hopping part of the generator along each
    axis; its left-right expectation is the derivative of ``theta`` with respect to the
    bias along that axis.
    """

    def __init__(self, case, L, x, y, device, *, z=None):
        self.z = z
        self.case, self.L, self.x, self.y, self.device = case, L, float(x), float(y), device
        self.mpo = mpo(case, L, x, y, z=z)
        self.transposed = transpose(self.mpo)
        self.right = [op_tensor(site, device) for site in self.mpo]
        self.left = [op_tensor(site, device) for site in self.transposed]
        self.current_mpo = {axis: mpo(case, L, x, y, axis, z=z) for axis in "xyz"[: case.dim]}
        self.current = {
            axis: [channel(site, False, device) for site in w]
            for axis, w in self.current_mpo.items()
        }

    @property
    def sites(self):
        return self.L**self.case.dim

    def describe(self):
        return dict(
            self.case.describe(),
            L=self.L,
            x=self.x,
            y=self.y,
            **({} if self.z is None else {"z": float(self.z)}),
        )


def measure(field, right, left):
    """Biorthogonal expectation values of the principal pair.

    ``right`` and ``left`` are coupler frames optimized with ``field.right`` and
    ``field.left``.  Returns a record, the leading right state and the leading left state.
    The record holds the largest eigenvalue ``theta``, the scaled cumulant generating
    function per site, the mean currents along each axis per site, the relative residuals of
    both states, their Ritz values and the normalized left-right overlap.
    """
    n = field.sites
    v, right_ritz = one(right, field.mpo, field.device)
    u, left_ritz = one(left, field.transposed, field.device)
    ov = gram(u, ket=v)[0, 0]
    if not np.isfinite(ov) or ov == 0:
        raise ArithmeticError("left and right states have no usable overlap")
    theta = gram(u, field.mpo, ket=v)[0, 0] / ov
    row = dict(theta=float(theta), psi_site=float(theta / n))
    for axis in field.current:
        row[f"j_{axis}_site"] = float(
            gram(u, field.current_mpo[axis], ket=v, channels=field.current[axis])[0, 0] / (ov * n)
        )
    row.update(
        right_res=residual(v, field.mpo, theta, field.device),
        left_res=residual(u, field.transposed, theta, field.device),
        right_ritz=right_ritz,
        left_ritz=left_ritz,
        overlap=float(abs(ov) / np.sqrt(gram(v)[0, 0] * gram(u)[0, 0])),
    )
    return row, v, u


def step(field, right, left, bond, sweeps):
    """Optimize both chains at one field.  Returns the frames and the largest local residual."""
    max_local = 0.0
    for _ in range(sweeps):
        right, a = sweep(right, field.right, bond, local)
        left, b = sweep(left, field.left, bond, local)
        max_local = max(max_local, a, b)
    return right, left, max_local


def scan(case, L, fields, y, out, bond=32, sweeps=2, dev=None, resume=True, log=print, *, z=None):
    """Walk the biases ``fields`` at fixed ``y``, inheriting the pair of the previous field.

    Writes ``manifest.json``, a folder ``point_XX`` with ``right.npz``, ``left.npz`` and
    ``result.json`` per field, and ``scan.csv``.  A finished field is not recomputed, so an
    interrupted scan resumes where it stopped.  ``log`` receives one line per field; pass
    ``None`` for silence.  Returns the records.  Only open boundaries have a unique
    principal state in the full configuration space.
    """
    fields = np.asarray(fields, dtype=float)
    if (
        fields.ndim != 1
        or len(fields) < 2
        or not np.isfinite(fields).all()
        or np.any(np.diff(fields) <= 0)
    ):
        raise ValueError("fields must be a strictly increasing sequence")
    if bond < 2 or sweeps < 1 or L < 2 or (z is None) != (case.dim == 2):
        raise ValueError("require bond and L >= 2, positive sweeps and matching bias dimension")
    if case.bc != "open":
        raise ValueError(
            "periodic and reflecting boundaries need a fixed particle number; use open"
        )
    n = L**case.dim
    dev = device() if dev is None else dev
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    config = dict(
        case=case.describe(),
        L=L,
        y=float(y),
        z=z,
        bond=bond,
        sweeps=sweeps,
        fields=fields.tolist(),
        version=__version__,
    )
    manifest = out / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != config:
            raise ValueError(f"{out} holds a scan with different settings")
    else:
        manifest.write_text(json.dumps(config, indent=2) + "\n")
    right, left, rows = None, None, []
    for i, x in enumerate(fields):
        started = time.perf_counter()
        field = Tilted(case, L, float(x), y, dev, z=z)
        folder = out / f"point_{i:02d}"
        folder.mkdir(exist_ok=True)
        record, rfile, lfile = folder / "result.json", folder / "right.npz", folder / "left.npz"
        if resume and record.exists() and rfile.exists() and lfile.exists():
            row = json.loads(record.read_text())
            if (row["x"], row["sweeps"], row["bond"], row["model"]) != (
                float(x),
                sweeps,
                bond,
                field.describe(),
            ):
                raise ValueError(f"{record} does not belong to the requested scan")
            right, left = load_frame(rfile, dev, n), load_frame(lfile, dev, n)
        else:
            if right is None:
                right, left = initial(n, dev, 0), initial(n, dev, 1)
            right, left, max_local = step(field, right, left, bond, sweeps)
            row, _, _ = measure(field, right, left)
            save_frame(rfile, right, field, float(x), side="right")
            save_frame(lfile, left, field, float(x), side="left")
            row.update(
                x=float(x),
                model=field.describe(),
                sweeps=sweeps,
                bond=bond,
                max_local_residual=max_local,
                seconds=time.perf_counter() - started,
            )
            tmp = folder / "result.json.tmp"
            tmp.write_text(json.dumps(row, indent=2) + "\n")
            tmp.replace(record)
        rows.append(row)
        if log:
            log(
                f"ASEP L={L}  point {i + 1}/{len(fields)}  x={x:.6g}  theta/N={row['psi_site']:.10g}  "
                f"Jx/N={row['j_x_site']:.8g}  residual={max(row['right_res'], row['left_res']):.1e}"
            )
    with open(out / "scan.csv", "w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=COLUMNS if case.dim == 2 else (*COLUMNS, "j_z_site"),
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)
    return rows
