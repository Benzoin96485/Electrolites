"""Replay DFT/MRCI(2) spectra and reference refinement against GRaCI.

python -m benchmarks.dftmrci2_graci --inputs DIR
# Run graci calc.inp > calc.out in each subdirectory, then
python -m benchmarks.dftmrci2_graci --extract DIR
python -m benchmarks.dftmrci2_graci
"""

import argparse
import json
from pathlib import Path
import re
from time import perf_counter

import h5py
import numpy as np

from benchmarks import dftmrci_graci as ref, dftmrci_polyenes as poly
from electrolites import dftmrci2 as pt

DATA = Path(__file__).with_name("data") / "dftmrci2_graci.json"
POLY = "c4_6_0_1 c4_6_0_2 c6_6_1_2 c6_6_0_1 c8_6_0_1 c8_6_0_2 c4_10_0_1 c8_8_0_1 c10_6_0_1 c10_6_0_2 c12_6_0_1".split()
# Reference case, buffer count, regularizer, number of iterations.
CASES = {key: (key, 10, "isa", 1) for key in ref.CASES}
for key in ("water_s", "h2co_t_short", "ethene_s", "h4_t"):
    for label, options in [
        ("no_buffer", (0, "isa", 1)),
        ("sigma", (3, "sigmap", 1)),
        ("refine", (5, "isa", 2)),
    ]:
        CASES[key + "_" + label] = (key, *options)
CASES.update({key: (key, 10, "isa", poly._params(key)[3]) for key in POLY})


def params(name):
    key, _, _, _ = CASES[name]
    if name in POLY:
        n, k, spin, _ = poly._params(name)
        return poly.geometry(n), spin, 6, k, k, 1.0, "r2016"
    return ref.MOLECULES[key.split("_")[0]], *ref.CASES[key]


def input_text(name):
    key, nbuf, reg, cycles = CASES[name]
    text = ref._template(*params(name), cycles=cycles, ddci2=key.endswith("_ddci2"))
    text = text.replace("$dftmrci section", "$dftmrci2 section")
    return text.replace(
        " diag_tol = 1e-10",
        f" truncate = False\n regularizer = {reg}\n nbuffer = [{nbuf}]",
    )


def extract(folder, name):
    assert (folder / "calc.inp").read_text() == input_text(name)
    log = (folder / "calc.out").read_text()
    assert "DFT/MRCI(2) Eigenstates" in log and "Transitions, initial state" in log

    def counts(pattern):
        return list(map(int, re.findall(pattern + r":\s+([0-9]+)", log)))

    nref = counts("Number of configurations in the reference space")
    damped = counts("Number of damped strong perturbers")
    weights = re.findall(r"State\s+W\(R\)\s*\n\s*-+\n((?: +\d+ +[\d.]+\s*\n)+)", log)
    assert len(nref) == len(damped) == len(weights) == CASES[name][3]
    raw = [float(x.split()[1]) for x in weights[-1].splitlines() if x.strip()]
    with h5py.File(folder / "calc.chkpt.h5") as data:
        calc = data["Dftmrci2.valence"]
        trans = data["Transition.spectrum"]
        result = dict(
            nmo=int(calc.attrs["nmo"]),
            ncsf=counts("CSF basis dimension")[-1],
            nref=nref,
            damped=damped[-1],
            weights=raw,
            scf=float(data["Scf.default"].attrs["energy"]),
            e_ref=calc["NUMPY.ref_ener"][0].tolist(),
            e_tot=calc["NUMPY.energies"][...].tolist(),
            f=trans["NUMPY.oscstr.0.f0iso_l"][...].tolist(),
            mu=np.abs(trans["NUMPY.multipole.0.e_dipole_l"][...]).tolist(),
        )
    assert len(result["e_tot"]) == len(raw) == params(name)[2]
    return result


def run(data, name, backend):
    key, nbuf, reg, cycles = CASES[name]
    _, spin, roots, k, ne, cut, model = params(name)
    nmo = int(np.count_nonzero(data.mo_energy < min(1.0, cut)))
    selection = None if cycles == 1 else pt.Refinement(max_cycles=cycles)
    return pt.kernel(
        data,
        k,
        ne,
        nroots=roots,
        spin=spin,
        model=model,
        nmo=nmo,
        max_rank=8,
        ddci2=key.endswith("_ddci2"),
        nbuffer=nbuf,
        regularizer=reg,
        refinement=selection,
        backend=backend,
        max_det=600000,
    )


def compare(data, name, row, backend):
    start = perf_counter()
    out = run(data, name, backend)
    elapsed = perf_counter() - start
    f = out.oscillator_strength()[1:]
    mu = np.abs([out.dipole(0, i) for i in range(1, len(out.e_tot))]).T
    errors = poly._errors(out, mu, f, row)
    w = max(abs(out.raw_reference_weight - row["weights"]))
    history = out.history or (out,)
    labels = [stage.nref for stage in history]
    print(
        f"{name:22} {out.ndet:7} det  {out.ncsf:6}/{row['ncsf']} CSF  "
        f"{out.coupling_nnz:9} QP links  refs {labels}/{row['nref']}  "
        f"{elapsed:.3f} s  E0 {errors['e_ref']:.3g}  E {errors['e_tot']:.3g}  "
        f"f {errors['f']:.3g}  |mu| {errors['mu']:.3g}  W {w:.3g}",
        flush=True,
    )
    cut = params(name)[5]
    assert abs(data.e_tot - row["scf"]) < 1e-8
    assert np.count_nonzero(data.mo_energy <= cut) == row["nmo"]
    assert out.ncsf == row["ncsf"] and labels == row["nref"]
    assert len(out.damped_csf) == row["damped"]
    assert w <= 5.01e-7
    assert errors["e_ref"] < 1e-9 and errors["e_tot"] < 1e-9
    assert errors["f"] < 1e-7 and errors["mu"] < 1e-7
    return errors


def replay(keys, backend):
    archive = json.loads(DATA.read_text())
    assert archive["revision"] == ref.REVISION
    cache = {}
    errors = []
    for key in keys:
        geom = params(key)[0]
        if geom not in cache:
            cache[geom] = ref._native(geom)
        errors.append(compare(cache[geom], key, archive["cases"][key], backend))
    print("Maximum errors", {k: max(e[k] for e in errors) for k in errors[0]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inputs", type=Path)
    mode.add_argument("--extract", type=Path)
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    if args.inputs:
        for name in args.case or CASES:
            path = args.inputs / name
            path.mkdir(parents=True, exist_ok=True)
            (path / "calc.inp").write_text(input_text(name))
    elif args.extract:
        records = {name: extract(args.extract / name, name) for name in CASES}
        archive = dict(
            revision=ref.REVISION, epshij=1e-12, polyene_ref_tol=1e-10, cases=records
        )
        DATA.write_text(json.dumps(archive, indent=2) + "\n")
    else:
        replay(args.case or CASES, "gpu" if args.gpu else "cpu")
