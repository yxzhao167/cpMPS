"""Forward scan in the bias with per-field candidate enrichment.

The scan walks a list of biases from small to large.  At every field the coupler of the
previous field is enriched with a competing direction, the two leading Ritz states are
selected in the enlarged span, and the coupler is optimized by a few DMRG round trips.
The result of a field is saved as a checkpoint and a ``result.json``; a finished field is
never recomputed, so an interrupted scan resumes where it stopped.

A scan locates where the branches cross.  The accuracy of a wave function at a given
field is a separate question: see :mod:`cpmps.certify`.
"""
import csv
import json
import time
from pathlib import Path

import numpy as np

from . import __version__
from .candidates import candidates
from .contractions import FieldOperators, device, gram, metadata
from .io import load_frame, save_frame
from .mps import sweep
from .ritz import combine, low_gram, measure, project, select
from .states import product, seed


def _remove_vacuum(frame, dev):
    """Subtract the exact all-empty amplitude from each FA chain target."""
    vacuum = product([[1.0, 0.0]] * len(frame), dev)
    amplitudes = gram(vacuum, ket=frame)
    transform = np.vstack([np.eye(frame[0].shape[0]), -amplitudes])
    return project(combine(frame, vacuum), transform, dev)


TOLERANCE = {"theta": 2e-10, "low": 2e-6, "residual": 5e-7, "activity_per_site": 2e-7}


def step(model, s, frame, checkpoint, dev, bond=96, sweeps=1, cap=256, nmax=4, shift=0.0):
    """One field of the scan: enrich, select, optimize, save and read back.

    ``frame`` is the coupler inherited from the previous field.  Returns the stored coupler
    and the record of this field.
    """
    started = time.perf_counter()
    ops = FieldOperators(model.mpo(s), dev, shift=shift, jumps=model.mpo(s, jumps_only=True))
    extra, record = candidates(model, s, dev, cap, nmax)
    for candidate in extra:
        frame = combine(frame, candidate)
    if record["kind"] == "low-escape":
        # The last column is the candidate.  Its moments through the chain must agree with
        # an independent configuration-space calculation.
        S, H, HH = ops.moments(frame)
        P = low_gram(frame, nmax)
        norm, mean = S[-1, -1], H[-1, -1] / S[-1, -1]
        measured = np.array([norm, mean + shift, HH[-1, -1] / norm - mean**2, P[-1, -1] / norm])
        if np.max(abs(measured - np.array(record["reference"]))) > 3e-9:
            raise ValueError(
                "the candidate direction disagrees with its configuration-space moments"
            )
    optimizer = (
        FieldOperators(model.optimization_mpo(s), dev, shift=shift) if model.exclude_empty else ops
    )
    coefficients, energies = select(frame, optimizer)
    frame = project(frame, coefficients, dev)
    max_local = 0.0
    for _ in range(sweeps):
        frame, local = sweep(frame, optimizer.sweep, bond)
        max_local = max(max_local, local)
    if model.exclude_empty:
        frame = _remove_vacuum(frame, dev)
    row, C, _ = measure(frame, ops, model.volume, nmax)
    frame = project(frame, C, dev)
    save_frame(checkpoint, frame, model, s)
    # Audit the tensors that were actually stored, including the full second moment.
    stored = load_frame(checkpoint, dev, model.n)
    again, _, _ = measure(stored, ops, model.volume, nmax)
    for key, tolerance in TOLERANCE.items():
        if key in row and np.max(abs(np.array(again[key]) - np.array(row[key]))) > tolerance:
            raise ValueError(f"the stored coupler does not reproduce {key}")
    row.update(
        model=model.describe(),
        volume=model.volume,
        s=float(s),
        sweeps=sweeps,
        bond=bond,
        max_local_residual=max_local,
        candidate=record,
        selected_energies=energies.tolist(),
        seconds=time.perf_counter() - started,
    )
    return stored, row


def settings(model, bond, sweeps, cap, nmax, shift):
    return dict(
        model=model.describe(),
        bond=bond,
        sweeps=list(sweeps),
        cap=cap,
        nmax=nmax,
        shift=shift,
        version=__version__,
    )


def scan(
    model,
    fields,
    out,
    bond=96,
    sweeps=(4, 1),
    cap=256,
    dev=None,
    seed_value=12345,
    nmax=4,
    shift=0.0,
    resume=True,
    log=print,
):
    """Scan ``model`` over ``fields``; write checkpoints, records and ``scan.csv``.

    ``sweeps`` gives the DMRG round trips at the first field and at every later one.
    ``log`` receives one line per field; pass ``None`` for silence.  Returns the records.
    """
    fields = np.asarray(fields, dtype=float)
    if (
        fields.ndim != 1
        or len(fields) < 2
        or not np.isfinite(fields).all()
        or np.any(np.diff(fields) <= 0)
    ):
        raise ValueError("fields must be a strictly increasing sequence")
    if bond < 2 or len(sweeps) != 2 or min(sweeps) < 1 or cap < 1 or nmax < 0:
        raise ValueError("require bond >= 2, positive sweep counts and cap, and nmax >= 0")
    dev = device() if dev is None else dev
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    config = settings(model, bond, sweeps, cap, nmax, shift)
    config.update(fields=fields.tolist(), seed=int(seed_value))
    manifest = out / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != config:
            raise ValueError(f"{out} holds a scan with different settings")
    else:
        manifest.write_text(json.dumps(config, indent=2) + "\n")
    rows, frame = [], None
    for i, s in enumerate(fields):
        folder = out / f"point_{i:02d}"
        folder.mkdir(exist_ok=True)
        record, checkpoint = folder / "result.json", folder / "coupler.npz"
        count = sweeps[0] if i == 0 else sweeps[1]
        if resume and record.exists() and checkpoint.exists():
            row = json.loads(record.read_text())
            if (row["s"], row["sweeps"], row["model"], row["candidate"]["cap"]) != (
                float(s),
                count,
                model.describe(),
                cap,
            ):
                raise ValueError(f"{record} does not belong to the requested scan")
            frame = load_frame(checkpoint, dev, model.n)
        else:
            if frame is None:
                frame = seed(model, dev, seed_value)
            frame, row = step(
                model, float(s), frame, checkpoint, dev, bond, count, cap, nmax, shift
            )
            tmp = folder / "result.json.tmp"
            tmp.write_text(json.dumps(row, indent=2) + "\n")
            tmp.replace(record)
        if log:
            log(
                f"{model.name} L={model.L} dim={model.dim}  point {i + 1}/{len(fields)}  s={s:.6g}  "
                f"theta/N={row['theta'][0]/model.volume:.10g}  low={row['low'][0]:.6f}  "
                f"residual={max(row['residual']):.1e}"
            )
        rows.append(row)
    rows = with_susceptibility(rows)
    write_csv(out / "scan.csv", rows)
    (out / "complete.json").write_text(
        json.dumps(dict(count=len(rows), device=metadata(dev), **config), indent=2) + "\n"
    )
    return rows


def with_susceptibility(rows):
    """Activity susceptibility from central finite differences of the activity."""
    a = np.array([row["activity_per_site"][0] for row in rows])
    s = np.array([row["s"] for row in rows])
    chi = np.full(len(rows), np.nan)
    chi[1:-1] = -np.gradient(a, s)[1:-1]
    for row, value in zip(rows, chi):
        row["susceptibility"] = float(value)
    return rows


def write_csv(path, rows):
    """One line per field with the leading observables."""
    columns = [
        "s",
        "theta",
        "theta_1",
        "theta_per_site",
        "ritz_gap",
        "residual_0",
        "residual_1",
        "low_0",
        "low_1",
        "jump_per_site",
        "activity_per_site",
        "escape_per_site",
        "susceptibility",
        "candidate_theta",
        "seconds",
    ]
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                dict(
                    s=row["s"],
                    theta=row["theta"][0],
                    theta_1=row["theta"][1],
                    theta_per_site=row["theta"][0] / row["volume"],
                    ritz_gap=row["ritz_gap"],
                    residual_0=row["residual"][0],
                    residual_1=row["residual"][1],
                    low_0=row["low"][0],
                    low_1=row["low"][1],
                    jump_per_site=row["jump_per_site"][0],
                    activity_per_site=row["activity_per_site"][0],
                    escape_per_site=row["escape_per_site"][0],
                    susceptibility=row["susceptibility"],
                    candidate_theta=row["candidate"].get("restricted_theta", ""),
                    seconds=row["seconds"],
                )
            )


def load_rows(out):
    """The records of a finished or partial scan, sorted by field."""
    return [
        json.loads(path.read_text())
        for path in sorted(
            Path(out).glob("point_*/result.json"), key=lambda p: int(p.parent.name[6:])
        )
    ]
