"""Contractions of shared matrix product states with matrix product operators.

All functions run in double precision on CPU or on a CUDA device.  Large intermediate
objects never leave the device: only the small Gram matrices are returned as numpy
arrays.
"""
import ctypes
import warnings

import numpy as np
import torch
from scipy.sparse import bmat, csr_matrix

from .models import shift as shift_mpo


def device(name=None, memory_mib=None):
    """Return a torch device and select full double precision arithmetic.

    ``name`` is ``"cuda"``, ``"cuda:0"``, ``"cpu"`` or ``None`` (CUDA when available).
    ``memory_mib`` caps the memory the caching allocator may reserve on the device.
    """
    if name is None:
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name != "cpu" and not name.startswith("cuda"):
        raise ValueError("device must be cpu, cuda, or cuda:N")
    if name.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable; use device('cpu') or install a CUDA build of PyTorch"
            )
        d = torch.device(name)
        if memory_mib is not None:
            total = torch.cuda.get_device_properties(d).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1.0, memory_mib * 2**20 / total), d)
        torch.backends.cuda.matmul.allow_tf32 = False
    else:
        d = torch.device("cpu")
    torch.zeros(1, dtype=torch.float64, device=d)  # initialize the context
    return d


def tensor(x, d):
    """Copy a contiguous float64 numpy array to the device."""
    a = np.require(x, dtype=np.float64, requirements=["C", "W"])
    if not a.size:
        return torch.empty(a.shape, dtype=torch.float64, device=d)
    return torch.frombuffer(a, dtype=torch.float64).reshape(a.shape).to(d)


def array(t):
    """Copy a device tensor to a float64 numpy array."""
    t = t.detach().to("cpu", torch.float64).contiguous()
    return (
        np.frombuffer(ctypes.string_at(t.data_ptr(), t.numel() * 8), dtype=np.float64)
        .reshape(tuple(t.shape))
        .copy()
    )


def metadata(d):
    """Hardware and software description used in result files."""
    if d.type == "cuda":
        torch.cuda.synchronize(d)
        return dict(
            backend="cuda",
            dtype="float64",
            gpu=torch.cuda.get_device_name(d),
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
        )
    return dict(backend="cpu", dtype="float64", torch=str(torch.__version__))


def channels(site, squared):
    """The four physical blocks of one MPO site, or of its square, as sparse matrices.

    ``site`` is ``(left_bond, right_bond, terms)``.  For the square the left and right
    bonds are squared and the operator of a term pair is the product.
    """
    a, b, terms = site
    if squared:
        terms = [(i * a + k, j * b + l, op @ op2) for i, j, op in terms for k, l, op2 in terms]
        a, b = a * a, b * b
    rows, cols, values = [], [], []
    for i, j, op in terms:
        rows.append(i)
        cols.append(j)
        values.append(op)
    values = np.array(values) if values else np.zeros((0, 2, 2))
    result = {}
    for u in range(2):
        for v in range(2):
            block = csr_matrix((values[:, u, v], (rows, cols)), shape=(a, b))
            block.eliminate_zeros()
            result[u, v] = block
    return result


def csr_channel(csr, d):
    """A scipy CSR matrix as a torch sparse operator tensor.

    PyTorch announces its CSR type as a beta feature on every construction; the notice is
    suppressed here.  The sparse path agrees with the dense one to rounding, which the
    tests check against dense references.
    """
    index = lambda a: torch.tensor(a.tolist(), dtype=torch.int32, device=d)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")
        return torch.sparse_csr_tensor(
            index(csr.indptr), index(csr.indices), tensor(csr.data, d), size=csr.shape, device=d
        )


def channel(site, squared, d):
    """One MPO site as a (2*a, 2*b) operator tensor, dense when small and sparse otherwise."""
    c = channels(site, squared)
    csr = bmat([[c[i, j] for j in (0, 1)] for i in (0, 1)], format="csr")
    csr.eliminate_zeros()
    if max(csr.shape) <= 36:
        return tensor(csr.toarray(), d)
    return csr_channel(csr, d)


def op_tensor(site, d):
    """One MPO site as a dense (a, 2, 2, b) tensor."""
    a, b, terms = site
    arr = np.zeros((a, 2, 2, b))
    for i, j, m in terms:
        arr[i, :, :, j] += m
    return tensor(arr, d)


def gram(frame, w=None, square=False, ket=None, *, channels=None):
    """Gram matrix ``<bra| O |ket>`` of the targets in ``frame``.

    ``w`` is an MPO (a list of ``(a, b, terms)``) or ``None`` for the overlap; with
    ``square`` the operator is ``w @ w``.  ``ket`` gives an independent bra state, which
    is required for non-symmetric operators: the result is then returned unsymmetrized.
    ``channels`` reuses the operator tensors of ``w`` built once for a field.
    """
    own = ket is None
    if own:
        ket = frame
    d = frame[0].device
    env = torch.ones((1, 1, 1), device=d, dtype=torch.float64)
    for j in range(len(frame) - 1, -1, -1):
        t = frame[j]
        right = t.shape[2]
        left = ket[j].shape[0]
        p0 = t[:, 0, :].contiguous()
        p1 = t[:, 1, :].contiguous()
        q0, q1 = (p0, p1) if own else (ket[j][:, 0, :].contiguous(), ket[j][:, 1, :].contiguous())
        if w is None:
            env = (p0 @ env @ q0.T) + (p1 @ env @ q1.T)
            continue
        a, b, _ = w[j]
        a = a * a if square else a
        b = b * b if square else b
        q = torch.cat([(env @ p.T).reshape(b, right * left) for p in (q0, q1)], dim=0)
        c = channel(w[j], square, d) if channels is None else channels[j]
        v = (c @ q).reshape(2, a, right, left)
        env = p0 @ v[0] + p1 @ v[1]
    mat = array(env[0])
    if not own:
        return mat
    scale = max(1.0, np.max(abs(mat)))
    if np.max(abs(mat - mat.T)) > 1e-10 * scale:
        raise ValueError("asymmetric contraction")
    return (mat + mat.T) * 0.5


class FieldOperators:
    """State-independent operators of one bias ``s``, built once and reused.

    Holds the sweep tensors of ``H_s`` and the contraction channels of ``H_s - shift``
    and of its square.  Building the squared channels dominates the cost of a field
    point; every contraction at that point shares them.
    """

    def __init__(self, mpo, device, shift=0.0, jumps=None):
        self.mpo = list(mpo)
        self.shifted = shift_mpo(self.mpo, shift)
        self.shift = shift
        self.device = device
        self.sweep = [op_tensor(site, device) for site in self.mpo]
        self.linear = [channel(site, False, device) for site in self.shifted]
        self.squared = [channel(site, True, device) for site in self.shifted]
        self.jumps_mpo = None if jumps is None else list(jumps)
        self.jumps = None if jumps is None else [channel(site, False, device) for site in jumps]

    def moments(self, frame):
        """Overlap ``S``, shifted linear moment and shifted second moment."""
        w = self.shifted
        return (
            gram(frame),
            gram(frame, w, channels=self.linear),
            gram(frame, w, True, channels=self.squared),
        )

    def jump_moment(self, frame):
        """Gram matrix of the weighted jump part ``exp(-s) T``."""
        if self.jumps is None:
            raise ValueError("this field has no jump operator")
        return gram(frame, self.jumps_mpo, channels=self.jumps)
