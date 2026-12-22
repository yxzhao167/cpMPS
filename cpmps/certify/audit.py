"""Fixed-field certification of the principal state of a coupler.

For the two-dimensional FA model the third level of ``-H_s`` can be bounded independently
of any variational state.  Together with the full residual Gram matrix of a coupler this
gives a numerical lower bound on the squared overlap of its leading Ritz state with the
true principal state.  When the bound falls short, the coupler is enlarged by its two
residual directions and reassessed; an enlargement is kept only when the certified bound
improves and the leading Ritz value does not get worse.
"""
import json
import time
from pathlib import Path

import numpy as np

from ..contractions import FieldOperators, device
from ..models import Model
from ..ritz import solve
from . import spectrum
from .bounds import ENERGY_PAD, GRAM_PAD, SHIFT, assess, response
from .refine import enrich

METHOD = "strip-inertia-v1"


def transfer(L, field, anchor, bound):
    """Carry a third-level bound from bias ``anchor`` to ``field``.

    The off-diagonal entries of the generator are proportional to ``exp(-s)``, so the
    operator changes by at most ``[2L(L-1) - 1] |exp(-s) - exp(-s0)|`` in norm.
    """
    return bound - (2 * L * (L - 1) - 1) * (abs(np.expm1(anchor - field)) * np.exp(-anchor) + 3e-15)


def cached(L, s, cache):
    """Third-level bounds already certified for this lattice, carried to the bias ``s``."""
    sources = []
    for path in sorted((Path(cache) / f"L{L}").glob("*.json")):
        record = json.loads(path.read_text())
        if record["L"] != L or record["method"] != METHOD:
            raise ValueError(f"{path}: not a certified strip count for L = {L}")
        sources.append(
            dict(
                method=METHOD,
                file=str(path),
                s=record["s"],
                E3_lower=transfer(L, s, record["s"], record["E3_lower"]),
            )
        )
    return sources


def count(L, s, centre, cache, memory_mib):
    """Certify a third-level bound with the interlaced strip count.

    The clipping threshold starts above ``centre`` and adapts when a strip workspace
    would exceed the memory budget.  Returns the source record or ``None``.
    """
    folder = Path(cache) / f"L{L}"
    folder.mkdir(parents=True, exist_ok=True)
    queue = [round(max(0.12, centre + extra), 5) for extra in (0.12, 0.26, 0.40)]
    tried, fitting = set(), None
    while queue and len(tried) < 6:
        cut = queue.pop(0)
        if cut in tried:
            continue
        tried.add(cut)
        target = folder / f"{s.hex()}_{cut}.json"
        try:
            if not target.exists():
                spectrum.build(L, s, cut, memory_mib * 2**20, target)
            record = json.loads(target.read_text())
            return dict(method=METHOD, file=str(target), s=s, E3_lower=record["E3_lower"])
        except spectrum.Limit as error:
            message = str(error)
            if any(
                key in message
                for key in (
                    "global strip overlap",
                    "product rank budget",
                    "independent local inertia",
                    "sparse strip modes",
                )
            ):
                low = fitting if fitting is not None else max(0.05, centre - 0.10)
                if cut - low > 0.01:
                    queue = [round((cut + low) / 2, 5)]
                    continue
            return None
        fitting = cut
    return None


def audit(
    frames,
    L,
    s,
    goal=0.99,
    rounds=2,
    dev=None,
    cache=None,
    fresh=False,
    memory_mib=2048,
    names=None,
    shift=SHIFT,
    bond=None,
    return_frames=False,
):
    """Certify each coupler in ``frames`` at bias ``s`` on the ``L x L`` FA lattice.

    ``frames`` are couplers (lists of tensors).  ``goal`` is the requested lower bound on
    the squared overlap.  ``rounds`` bounds the residual enrichments per coupler; ``0``
    only assesses.  Certified strip counts are kept under ``cache`` and reused; without a
    ``cache`` no third level is certified and the report says so.  Returns the report: one
    entry per input with its bound, its limiting factor and its history.  With
    ``return_frames`` the report also carries the final coupler of every input.
    """
    if s < 0:
        raise ValueError("FA certification requires a nonnegative bias and c=0.5")
    if not 0 < goal < 1:
        raise ValueError("goal must lie strictly between 0 and 1")
    started = time.perf_counter()
    dev = device() if dev is None else dev
    names = names or [f"history{i + 1}" for i in range(len(frames))]
    model = Model("fa", L, 2)
    sources = [] if (cache is None or fresh) else cached(L, s, cache)
    states = []
    for name, frame in zip(names, frames):
        ops = FieldOperators(model.mpo(s), dev, shift=shift)
        E, G, C, rank = solve(ops.moments(frame), shift)
        states.append(dict(name=name, frame=frame, ops=ops, E=E, G=G, C=C, rank=rank))

    def best():
        return max((source["E3_lower"] for source in sources), default=None)

    unresolved = any(
        assess(st["E"], st["G"], best(), goal)["status"]
        in ("third_level_unresolved", "coupler_subspace_unresolved")
        for st in states
    )
    stops = []
    if states and (unresolved or fresh) and cache is None:
        # Without a place to keep certified counts nothing can be certified.
        stops.append(dict(stage="spectrum", reason="no cache directory for the certified count"))
    if states and (unresolved or fresh) and cache is not None:
        centre = max(st["E"][1] for st in states)
        found = count(L, s, centre, cache, memory_mib)
        if found is None:
            stops.append(
                dict(stage="spectrum", reason="no certified third level within the budget")
            )
        else:
            sources.append(found)
    rows, final = [], []
    for st in states:
        row = assess(st["E"], st["G"], best(), goal)
        frame, E, G, C, rank, ops = st["frame"], st["E"], st["G"], st["C"], st["rank"], st["ops"]
        row["trajectory"] = [
            dict(round=0, accepted=True, F_lower=row["F_lower"], residuals=row["residuals"])
        ]
        for step_no in range(1, rounds + 1):
            if (
                row["status"] not in ("mixing_unresolved", "coupler_subspace_unresolved")
                or row.get("complement_gap", 0) <= 0
            ):
                break
            try:
                enlarged, moments, coefficients, original = enrich(frame, ops, bond)
            except ValueError as error:
                row["trajectory"].append(dict(round=step_no, accepted=False, reason=str(error)))
                row["refinement_stop"] = str(error)
                break
            newE, newG, _, newrank = solve(moments, shift)
            candidate = dict(assess(newE, newG, best(), goal), rank=newrank)
            gain = candidate["F_lower"] - row["F_lower"]
            merit = gain > 1e-12 or (
                gain == 0 and all(a < b for a, b in zip(candidate["residuals"], row["residuals"]))
            )
            if not (merit and newE[0] <= E[0] + 2 * ENERGY_PAD):
                row["trajectory"].append(
                    dict(
                        round=step_no,
                        accepted=False,
                        F_lower=candidate["F_lower"],
                        residuals=candidate["residuals"],
                    )
                )
                row["refinement_stop"] = "no certified improvement over the retained state"
                break
            _, _, sigma, defect = response(moments, original, shift, ENERGY_PAD, GRAM_PAD)
            enclosure = (max(0, np.linalg.eigvalsh(defect)[-1]) + GRAM_PAD) / row["complement_gap"]
            row = {
                **candidate,
                "trajectory": row["trajectory"]
                + [
                    dict(
                        round=step_no,
                        accepted=True,
                        F_lower=candidate["F_lower"],
                        residuals=candidate["residuals"],
                    )
                ],
                "response_at_previous_ritz": dict(
                    diag_difference=sigma[1, 1] - sigma[0, 0],
                    off_diagonal=sigma[1, 0],
                    remainder_norm_upper=enclosure,
                ),
            }
            frame, E, G, rank = enlarged, newE, newG, newrank
        if (
            row["status"] == "mixing_unresolved"
            and np.linalg.eigvalsh(G)[0] >= 0
            and assess(E, G, best(), goal, eg=0.0, rg=0.0)["F_lower"] >= goal
        ):
            row["status"] = "numerical_resolution"
        rows.append(dict(name=st["name"], retained_rank=rank, **row))
        final.append(frame)
    passed = all(r["status"] == "pass" for r in rows)
    report = dict(
        L=L,
        s=s,
        model=model.describe(),
        goal=goal,
        status="pass" if passed else "below_target",
        F_min=min((r["F_lower"] for r in rows), default=None),
        energy_pad=ENERGY_PAD,
        gram_pad=GRAM_PAD,
        spectral_sources=sources,
        stops=stops,
        states=rows,
        seconds=time.perf_counter() - started,
    )
    if return_frames:
        report["final_frames"] = final
    return report
