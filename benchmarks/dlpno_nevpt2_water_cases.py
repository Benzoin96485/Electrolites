"""Inputs and checked diagnostics for the RIJK methylene/water comparisons."""

import re

import numpy as np
from pyscf.lib import param

if __package__:
    from .dlpno_nevpt2_water import geometry
else:
    from dlpno_nevpt2_water import geometry


SUITES = ("water", "water81", "sizes", "separation")
BASIC = ("FIC", "Default")
SINGLE = ("DOij0", "DO0", "MKN0", "PNO0", "Full")
PROJECT = ("Projection", "ProjectionAll", "CompletePAO", "ProjectionDIIS")
RANK_SCAN = tuple(
    "Rank" + value
    for value in ("0", "1e-9", "4e-9", "6e-9", "8e-9", "2e-8", "5e-8", "1e-6", "1e-5")
)
SCAN = (
    "DOij1e-10",
    "DOij1e-8",
    "DOij1e-7",
    "DOij5e-7",
    "DOij1e-6",
    "DOij2e-6",
    "DOij5e-6",
    "DOij1e-5",
    "DOij2e-5",
    "DOij1e-4",
)
PRESETS = {
    "Default": (1e-8, 1e-2),
    "TightPNO": (1e-9, 0.005),
    "LoosePNO": (1e-7, 0.02),
}
KEYS = {"DOij": "t_cut_doij", "DO": "t_cut_do", "MKN": "t_cut_mkn", "PNO": "t_cut_pno"}


def two_fragments(axis, distance, swap=False):
    direction = dict(zip("xyz", np.eye(3))) | {"u": np.ones(3) / np.sqrt(3)}
    o = distance * direction[axis]
    water = [
        ("O", o),
        ("H", o + np.array([0.757, 0.586, 0.0])),
        ("H", o + np.array([-0.757, 0.586, 0.0])),
    ]
    return water + geometry(0) if swap else geometry(0) + water


def _case(atoms, swap=False):
    atom = "; ".join(
        sym + " " + " ".join(f"{x/param.BOHR:.12f}" for x in coords)
        for sym, coords in atoms
    )
    units = len(atoms) // 3
    return dict(
        atom=atom,
        n=2,
        spin=0,
        nfrozen=units,
        rijk=True,
        maxcore=2300 if units == 2 else 3600,
        ch2_start=3 if swap else 0,
    )


def cases(suite):
    if suite == "separation":
        for axis in "xyzu":
            for d in (6.0, 7.0, 8.0, 9.5):
                yield f"{axis}{d:.1f}", _case(two_fragments(axis, d))
        for d in (8.0, 9.5):
            yield f"swap-x{d:.1f}", _case(two_fragments("x", d, True), True)
    else:
        counts = {"water": (3, 8), "sizes": (12, 16, 23, 24), "water81": (26,)}
        for waters in counts[suite]:
            yield f"CH2-W{waters}", _case(geometry(waters))


def tags(label):
    extra = {
        "CH2-W8": ("DOij0", "DOij1e-6", "DOij1e-3"),
        "CH2-W26": ("TightPNO", "MKN1e-6", "DOij0"),
        "swap-x9.5": ("Projection", "ProjectionAll"),
        "x8.0": SINGLE + PROJECT + SCAN,
        "x9.5": SINGLE
        + PROJECT
        + RANK_SCAN
        + (
            "TightPNO",
            "LoosePNO",
            "DOij1e-12",
            "GlobalRank",
            "PNO1e-12",
            "DO0.0001",
            "DO0.03",
            "MKN1e-6",
        ),
        "z7.0": SINGLE + PROJECT,
        "y9.5": SINGLE,
    }
    return BASIC + extra.get(label, ())


def cuts(tag):
    if tag in BASIC or tag in PRESETS:
        return {}
    if tag == "Full":
        return {"DO": "0", "PNO": "0", "DOij": "0", "MKN": "0"}
    if tag == "GlobalRank":
        return {"MKN": "0", "DOij": "0"}
    if tag in RANK_SCAN:
        return {"DOij": "0", "PNO": tag[4:]}
    if tag in PROJECT:
        values = {"MKN": "0", "PNO": "0"}
        if tag == "ProjectionAll":
            values["DOij"] = "0"
        if tag == "CompletePAO":
            values["DO"] = "0"
        return values
    for key in KEYS:
        if tag.startswith(key):
            return {key: tag[len(key) :]}
    raise ValueError(f"unknown water control {tag}")


def customize(inp, tag):
    settings = "".join(f"  TCut{k} {v}\n" for k, v in cuts(tag).items())
    if tag == "ProjectionDIIS":
        settings += "  LevelShift 0\n  MaxDIIS 10\n"
    return inp.replace(" PTSettings\n", " PTSettings\n" + settings)


def options(tag):
    return dict(
        preset=tag if tag in ("LoosePNO", "TightPNO") else "NormalPNO",
        **{KEYS[k]: float(v) for k, v in cuts(tag).items()},
    )


def printed(tag):
    pno, do = PRESETS.get(tag, PRESETS["Default"])
    wanted = dict(
        t_cut_pno=pno, t_cut_do=do, t_cut_mkn=1e-3, t_cut_pre=1e-6, t_cut_fock=1e-5
    )
    for k, v in options(tag).items():
        if k in wanted:
            wanted[k] = v
    return wanted


def diagnostics(out, tag, nc):
    """Validate the printed H solve and retain the individual dipole tails."""

    def value(text, pattern):
        hits = re.findall(pattern + r"\s+\.{3}\s+([-+.\deE]+)", text, re.I)
        if len(hits) != 1:
            raise ArithmeticError(f"expected one {pattern}")
        return float(hits[0])

    fields = ("Max # vectors in DIIS", "Levelshift")
    expected = (10, 0.0) if tag == "ProjectionDIIS" else (7, 0.2)
    if tuple(value(out, k) for k in fields) != expected:
        raise ValueError("wrong DIIS controls")
    names = {"Vijab": "H", "Vija": "E", "Viab": "G", "Vij": "B", "Vi": "A", "Via": "D"}
    counts = dict(H=nc * (nc + 1) // 2, B=nc**2, E=nc**2, D=nc, A=nc, G=nc)
    stats = {}
    for block in out.split("DLPNO-NEVPT2 CALCULATION FOR ")[1:]:
        name = block.split()[0]
        if name not in names:
            continue
        k = names[name]
        tail = value(block, "Estimated Energy For SKIPPED Pairs")
        count = re.search(
            r"Number Of SKIPPED Pairs \(OUT OF\s*(\d+)\)\s*\.{3}\s*(\d+)", block, re.I
        )
        total, skipped = map(int, count.groups()) if count else (counts[k], 0)
        if total != counts[k] or not 0 <= skipped <= total or (not skipped and tail):
            raise ArithmeticError(f"inconsistent {k} screening statistics")
        stats[k] = dict(skipped=skipped, tail=tail)
        if k != "H":
            continue
        steps = re.findall(
            r"LMP2-Iter=\s*(\d+):\s*ELMP2=\s*([-+.\deE]+)\s+DE=\s*[-+.\deE]+"
            r"\s+RMAX=\s*([-+.\deE]+)([^\n]*)",
            block,
        )
        if not steps or steps[0][0] != "0" or "CONVERGED" not in steps[-1][-1]:
            raise ArithmeticError("incomplete H iteration trace")
        projected = value(block, "Correlation energy for non-screened pairs")
        pno = value(block, "Correction  energy from PAO to PNO")
        total_h = value(block, "Total correlation energy of Vijab")
        if abs(projected + tail + pno - total_h) > 2e-12:
            raise ArithmeticError("inconsistent H corrections")
        if (
            abs(projected - float(steps[-1][1])) > 2e-12
            or float(steps[-1][2]) > 1.05e-10
        ):
            raise ArithmeticError("unconverged projected H contribution")
        stats[k].update(
            projected=projected,
            pno=pno,
            first=float(steps[0][1]),
            initial_residual=float(steps[0][2]),
            last_residual=float(steps[-1][2]),
            last_step=int(steps[-1][0]),
        )
    if set(stats) != set(counts):
        raise ArithmeticError("missing class screening statistics")
    return stats


def audit(label, tag, record, result, errors):
    """Keep energy matches distinct from reproduced discrepancies.

    The tolerances and diagnostics below describe these archived controls.
    They are never applied by the solver or used to modify its energies.
    """
    row = record["results"][tag]
    cluster = label.startswith("CH2-W")
    tol = 1e-8 if cluster else 1e-10

    def require(condition, test):
        if not condition:
            raise ArithmeticError(f"{label} {tag} failed {test}, errors {errors}")

    require(np.isfinite(errors).all(), "finite energy")
    require(abs(errors[0] - sum(errors[1:])) < 1e-10, "class sum")
    if tag == "FIC":
        require(max(abs(errors)) < tol, "complete-space energy")
        return []
    issues = []
    err = dict(zip("ABCDEFGH", errors[1:]))
    info = row["screen"]
    require(max(abs(err[k]) for k in "ABCEFG") < tol, "A/B/C/E/F/G")
    for k in "ABEGH":
        count = info[k]["skipped"] - len(result.multipole_skipped[k])
        diff = result.dipole_tail[k] - info[k]["tail"]
        require(count == 0 and abs(diff) < 5e-11, f"{k} screening")
    if info["D"]["skipped"]:
        require(abs(err["D"]) < 3e-6, "explicit D")
        issues.append("D screen")
        d_fic = record["results"]["FIC"]["terms"]["D"]
        print(
            f"  D minus RI-FIC (Eh)  local {result.e_class['D'] - d_fic:+.6e}"
            f"  ORCA {row['terms']['D'] - d_fic:+.6e}",
            flush=True,
        )
    else:
        require(abs(err["D"]) < tol, "D")

    h = info["H"]
    fic_h = record["results"]["FIC"]["terms"]["H"]
    extra = len(result.diagonal_pao_additions)
    zero = sum(result.zero_rank_h.values())
    projected = result.projected["H"] - h["projected"]
    pno = result.pno_tail["H"] - h["pno"]
    print(
        f"  dD {err['D']:+.4e}  dH {err['H']:+.5e}  H skipped {h['skipped']}  "
        f"dH(projected) {projected:+.5e}  dH(PNO) {pno:+.5e}  "
        f"extended diagonals {extra}  zero-rank H {len(result.zero_rank_h)} "
        f"({zero:+.6e})",
        flush=True,
    )
    if extra:
        # The large downward excursion in the reported iterative term
        # must not be reproduced. Compare against the FIC control too.
        require(h["projected"] < fic_h - 0.005, "archived H excursion")
        require(projected > 0.005, "H discrepancy")
        require(
            abs(result.e_class["H"] - fic_h) < (0.002 if cluster else 0.001),
            "local H versus complete space",
        )
        issues.append("H domain coverage")
    else:
        require(abs(projected + zero) < tol, "H projection / zero-rank balance")
        require(abs(pno) < tol, "H PNO tail")
        if result.zero_rank_h:
            issues.append("zero-rank H")
    if not issues:
        require(max(abs(errors)) < tol, "total energy")
    return issues
