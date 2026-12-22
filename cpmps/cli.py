"""Command line entry points.

``python -m cpmps scan``     forward scan of a reversible model (FA, East, SSEP)
``python -m cpmps certify``  fidelity bound for a 2D FA checkpoint
``python -m cpmps asep``     open-boundary exclusion process with the biorthogonal solver
``python -m cpmps ising``    classical zero-field transfer matrix
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import __version__


def lattice(parser):
    parser.add_argument("--L", type=int, required=True, help="lattice size; the lattice is L^dim")
    parser.add_argument("--start", type=float, required=True, help="first bias")
    parser.add_argument("--stop", type=float, required=True, help="last bias")
    parser.add_argument("--points", type=int, default=7, help="number of biases")
    parser.add_argument("--bond", type=int, help="largest bond dimension")
    parser.add_argument(
        "--device", default=None, help="cpu, cuda or cuda:N (default: CUDA when available)"
    )
    parser.add_argument("--out", required=True, help="output directory of the scan")
    parser.add_argument("--no-resume", action="store_true", help="recompute finished fields")


def fields(start, stop, points):
    if points < 2 or stop <= start:
        raise SystemExit("--points must be at least 2 and --stop larger than --start")
    return np.linspace(start, stop, points)


def run_scan(args):
    from .contractions import device
    from .scan import scan
    from .models import Model

    model = Model(args.model, args.L, args.dim, args.c)
    scan(
        model,
        fields(args.start, args.stop, args.points),
        args.out,
        bond=96 if args.bond is None else args.bond,
        sweeps=tuple(args.sweeps),
        cap=args.cap,
        dev=device(args.device),
        resume=not args.no_resume,
    )


def run_certify(args):
    from .certify import audit
    from .contractions import device
    from .io import load_frame, read_metadata
    from .models import Model

    run, dev, passed = Path(args.run), device(args.device), True
    model, cache = Model("fa", args.L, 2), args.cache or run / "spectrum"
    for point in args.point:
        folder = run / f"point_{point:02d}"
        path = folder / "coupler.npz"
        meta = read_metadata(path)
        if meta["model"] != model.describe() or meta["s"] < 0:
            raise SystemExit(f"{path}: certification requires matching 2D FA, c=0.5 and s >= 0")
        frame = load_frame(path, dev, model.n)
        report = audit(
            [frame],
            args.L,
            meta["s"],
            goal=args.goal,
            rounds=args.rounds,
            dev=dev,
            cache=cache,
            names=[folder.name],
            memory_mib=args.memory,
        )
        (folder / "certify.json").write_text(json.dumps(report, indent=2) + "\n")
        row = report["states"][0]
        print(
            f"{folder.name}  s={report['s']:.6g}  status={row['status']}  F_lower={row['F_lower']:.12g}  "
            f"residuals={max(row['residuals']):.1e}"
        )
        for stop in report["stops"]:
            print(f"stopped at {stop['stage']}: {stop['reason']}")
        passed = passed and report["status"] == "pass"
    print(f"reports: {run}/point_XX/certify.json")
    return 0 if passed else 1


def run_asep(args):
    from .contractions import device
    from .nonhermitian import Case, scan

    if args.z is None and args.pz is not None:
        raise SystemExit("--pz requires --z")
    pz = args.pz if args.pz is not None else (args.px if args.z is not None else None)
    scan(
        Case("open", args.px, args.py, args.bx, args.by, pz=pz),
        args.L,
        fields(args.start, args.stop, args.points),
        args.y,
        args.out,
        bond=32 if args.bond is None else args.bond,
        sweeps=args.sweeps,
        z=args.z,
        dev=device(args.device),
        resume=not args.no_resume,
    )


def run_ising(args):
    from .ising import Cylinder, KC, strip

    if args.dim == 2:
        result = strip(args.width, KC if args.K is None else args.K, args.bond, args.steps)
    else:
        if args.K is None:
            raise SystemExit("--K is required for the 3D cylinder")
        result = Cylinder(args.width, args.K).train(args.bond, args.steps)
    print(json.dumps(result, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="cpmps",
        description="cpMPS: coupled matrix product states for classical lattice models",
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    reversible = sub.add_parser("scan", help="forward scan of a reversible model")
    reversible.add_argument("--model", choices=["fa", "east", "ssep"], required=True)
    reversible.add_argument(
        "--dim", type=int, default=2, choices=[1, 2, 3], help="spatial dimension (default 2)"
    )
    reversible.add_argument(
        "--c", type=float, default=0.5, help="creation rate of the constrained models (default 0.5)"
    )
    reversible.add_argument(
        "--sweeps",
        type=int,
        nargs=2,
        default=[4, 1],
        metavar=("FIRST", "LATER"),
        help="DMRG round trips at the first field and at every later one",
    )
    reversible.add_argument(
        "--cap", type=int, default=256, help="configurations of the low-escape candidate"
    )
    lattice(reversible)
    reversible.set_defaults(handler=run_scan)

    certify = sub.add_parser(
        "certify",
        help="certified fidelity bound of the principal state of the two-dimensional FA model",
    )
    certify.add_argument(
        "--run", required=True, help="directory of a scan of the two-dimensional FA model"
    )
    certify.add_argument("--L", type=int, required=True, help="lattice size of that scan")
    certify.add_argument(
        "--point", type=int, nargs="+", required=True, help="field indices to certify"
    )
    certify.add_argument(
        "--goal", type=float, default=0.999999, help="requested lower bound on the squared overlap"
    )
    certify.add_argument(
        "--rounds", type=int, default=2, help="residual enrichments per coupler; 0 only assesses"
    )
    certify.add_argument(
        "--cache", default=None, help="folder of certified strip counts (default: RUN/spectrum)"
    )
    certify.add_argument(
        "--memory", type=int, default=2048, help="memory budget of the strip count in MiB"
    )
    certify.add_argument("--device", default=None)
    certify.set_defaults(handler=run_certify)

    asep = sub.add_parser("asep", help="open-boundary exclusion process")
    asep.add_argument("--y", type=float, required=True, help="fixed bias along y")
    asep.add_argument("--z", type=float, help="enable a 3D cube with this z bias")
    asep.add_argument("--pz", type=float, help="hop rate along z (defaults to px)")
    asep.add_argument("--px", type=float, default=0.9, help="hop rate along x (default 0.9)")
    asep.add_argument("--py", type=float, default=0.9, help="hop rate along y (default 0.9)")
    asep.add_argument("--bx", type=float, default=0.5, help="reservoir rate along x (default 0.5)")
    asep.add_argument("--by", type=float, default=0.5, help="reservoir rate along y (default 0.5)")
    asep.add_argument("--sweeps", type=int, default=2, help="round trips per field and chain")
    lattice(asep)
    asep.set_defaults(handler=run_asep)

    ising = sub.add_parser("ising", help="classical zero-field Ising transfer matrix")
    ising.add_argument("--dim", type=int, default=2, choices=[2, 3])
    ising.add_argument("--width", type=int, required=True, help="periodic strip or plane width")
    ising.add_argument("--K", type=float, help="coupling (2D default: critical coupling)")
    ising.add_argument("--bond", type=int, default=16)
    ising.add_argument("--steps", type=int, default=140)
    ising.set_defaults(handler=run_ising)

    args = parser.parse_args(argv)
    return args.handler(args) or 0
