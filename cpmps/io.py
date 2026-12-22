"""Checkpoint files for shared coupler states.

A checkpoint is a compressed numpy archive holding the centre tensor ``center`` with
shape ``(1, 2, D, k)`` (``k`` targets on the last index), one tensor ``t1 ... t(n-1)``
per remaining site, and the metadata ``format``, ``sites``, ``model`` and ``s``.
"""
import json
import os
from pathlib import Path

import numpy as np

from .contractions import tensor, array

FORMAT = "cpmps/1"


def atomic_npz(path, **data):
    """Write a numpy archive through a temporary file and an atomic rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.npz")
    np.savez(tmp, **data)
    os.replace(tmp, path)


def save_frame(path, frame, model, s, **extra):
    """Save ``frame`` with the description of ``model`` and the bias ``s``."""
    atomic_npz(
        path,
        center=array(frame[0].permute(1, 2, 0))[None],
        **{f"t{i}": array(t) for i, t in enumerate(frame[1:], 1)},
        format=np.str_(FORMAT),
        sites=len(frame),
        model=np.str_(json.dumps(model.describe())),
        s=float(s),
        **extra,
    )


def read_metadata(path):
    """The metadata of a checkpoint, without loading the tensors."""
    with np.load(path, allow_pickle=False) as z:
        if str(z["format"]) != FORMAT:
            raise ValueError(f"{path}: not a {FORMAT} checkpoint")
        return dict(
            format=FORMAT, sites=int(z["sites"]), model=json.loads(str(z["model"])), s=float(z["s"])
        )


def load_frame(path, device, n=None, expanded=False):
    """Load a checkpoint as a frame on ``device``.

    ``n`` checks the number of sites.  An enriched checkpoint carries more than two
    centre columns together with Ritz coefficients; with ``expanded`` the full centre is
    returned, otherwise the two retained Ritz states.
    """
    with np.load(path, allow_pickle=False) as z:
        if str(z["format"]) != FORMAT:
            raise ValueError(f"{path}: not a {FORMAT} checkpoint")
        sites = int(z["sites"])
        if n is not None and sites != n:
            raise ValueError(f"{path}: expected {n} sites, found {sites}")
        if {k for k in z.files if k.startswith("t") and k[1:].isdigit()} != {
            f"t{i}" for i in range(1, sites)
        }:
            raise ValueError(f"{path}: wrong number of sites")
        T = z["center"]
        if T.ndim != 4 or T.shape[:2] != (1, 2) or T.shape[-1] < 2:
            raise ValueError(f"{path}: invalid centre tensor")
        if not expanded and T.shape[-1] != 2:
            if "ritz_coeff" not in z:
                raise ValueError(f"{path}: an enriched checkpoint needs Ritz coefficients")
            C = z["ritz_coeff"]
            if C.shape != (T.shape[-1], 2):
                raise ValueError(f"{path}: invalid Ritz coefficients")
            T = T @ C
        ts = [None] + [z[f"t{i}"] for i in range(1, sites)]
    bond = T.shape[2]
    frame = [tensor(T[0].transpose(2, 0, 1), device)]
    for a in ts[1:]:
        if a.ndim != 3 or a.shape[:2] != (bond, 2):
            raise ValueError(f"{path}: inconsistent bond dimension")
        bond = a.shape[2]
        frame.append(tensor(a, device))
    if bond != 1:
        raise ValueError(f"{path}: the last bond must have dimension one")
    return frame
