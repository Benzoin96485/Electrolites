"""p-DFT/MRCI controls. See docs/M5_DFT_MRCI_PRUNED.md."""

import argparse
import json
from pathlib import Path
import re
from time import perf_counter

import h5py
import numpy as np

from benchmarks import dftmrci2_graci as other
from benchmarks import dftmrci_graci as ref
from electrolites import dftmrci_pruned as pruned

DATA = Path(__file__).with_name("data") / "dftmrci_pruned_graci.json"

POLY = "c4_6_0_1 c6_6_0_1 c8_6_0_1 c4_10_0_1 c8_8_0_1 c10_6_0_1 c12_6_0_1".split()
CASES = {name: (name, 0.9, 0.005, 10) for name in list(ref.CASES) + POLY}
for k in ("ethene_t", "water_s", "h2co_t_short", "h4_s", "c8_6_0_1", "c12_6_0_1"):
    for suffix, values in [
        ("bare", (0.9, 0.0, 10)),
        ("tight", (0.99, 0.005, 10)),
        ("nb0", (0.9, 0.005, 0)),
    ]:
        CASES[k + "_" + suffix] = (k, *values)


def template(name):
    key, alpha, shift, extra = CASES[name]
    text = ref._template(
        *other.params(key),
        ddci2=key.endswith("_ddci2"),
        extra=(
            f"\n prune = True\n prune_thresh = {alpha}\n prune_extra = {extra}\n regfac = {shift}\n prune_qcorr = True"
        ),
    )
    if name == "c12_6_0_1_tight":
        text = text.replace(" diag_tol = 1e-10", " diag_tol = 1e-10\n diag_iter = 200")
    return text


def extract(folder, name):
    assert (folder / "calc.inp").read_text() == template(name)
    log = (folder / "calc.out").read_text()
    assert "Transitions, initial state" in log and "prune_qcorr" in log
    key = CASES[name][0]
    roots = other.params(key)[2]

    def count(pattern):
        values = re.findall(pattern + r":\s*(\d+)", log)
        assert values
        return int(values[0])

    with h5py.File(folder / "calc.chkpt.h5") as f:
        calc = f["Dftmrci.valence"]
        trans = f["Transition.spectrum"]
        result = dict(
            original=count("Original number of MRCI configurations"),
            retained=count("New number of MRCI configurations"),
            damped=count("Number of damped strong perturbers"),
            ncsf=count("CSF basis dimension"),
            nmo=int(calc.attrs["nmo"]),
            scf=float(f["Scf.default"].attrs["energy"]),
            e_ref=calc["NUMPY.ref_ener"][0].tolist(),
            e_tot=calc["NUMPY.energies"][...].tolist(),
            f=trans["NUMPY.oscstr.0.f0iso_l"][...].tolist(),
            mu=np.abs(trans["NUMPY.multipole.0.e_dipole_l"][...]).tolist(),
        )
    assert len(result["e_tot"]) == len(result["e_ref"]) == roots
    return result


def run(data, name, backend, mode):
    key, threshold, shift, nbuf = CASES[name]
    _, spin, roots, k, ne, cut, model = other.params(key)
    nmo = int(np.count_nonzero(data.mo_energy < min(1.0, cut)))
    options = dict(
        nroots=roots,
        spin=spin,
        model=model,
        nmo=nmo,
        max_rank=8,
        ddci2=key.endswith("_ddci2"),
        nbuffer=nbuf,
        backend=backend,
        max_det=600000,
        threshold=threshold,
    )
    if mode != "paper":
        options.update(
            criterion="csf",
            matching="nearest",
            regfac=shift,
            promote=mode == "all_flags",
        )
    return pruned.kernel(data, k, ne, **options)


def aligned(row):
    """Keep each corrected energy with the CI transition moment of its own root.

    A crossing after the external correction can leave the single-irrep
    checkpoint in variational order. Check the recorded strengths, which
    pair sorted energy gaps with transition moments in checkpoint order.
    Also return their discrepancy from the common-order formula.
    """
    e = np.asarray(row["e_tot"])
    order = np.argsort(e, kind="stable")
    assert order[0] == 0
    mu = np.asarray(row["mu"])
    dip2 = np.sum(mu**2, axis=0)
    gaps = e[order[1:]] - e[0]
    printed = np.asarray(row["f"])
    np.testing.assert_allclose(printed, 2.0 / 3.0 * gaps * dip2, atol=2e-12, rtol=0)
    same = 2.0 / 3.0 * (e[1:] - e[0]) * dip2
    return dict(
        row, e_tot=e[order], f=same[order[1:] - 1], mu=mu[:, order[1:] - 1]
    ), max(abs(printed - same))


def errors(out, row):
    row, _ = aligned(row)
    arrays = (
        out.e_ref,
        out.e_tot,
        out.oscillator_strength()[1:],
        np.abs([out.dipole(0, i) for i in range(1, len(out.e_tot))]).T,
    )
    return {
        key: float(np.max(abs(z - row[key])))
        for key, z in zip(("e_ref", "e_tot", "f", "mu"), arrays)
    }


def compare(data, name, row, backend, mode):
    start = perf_counter()
    out = run(data, name, backend, mode)
    seconds = perf_counter() - start
    report = out.screening
    err = errors(out, row)
    print(
        f"{mode:12} {name:22} {report.ncsf:7} -> {out.ncsf}/{row['ncsf']} CSFs "
        f"{len(out.configs)}/{row['retained']} cfg  {seconds:.2f}s "
        f"ref {err['e_ref']:.3g} E {err['e_tot']:.3g} f {err['f']:.3g} mu {err['mu']:.3g} "
        f"overlap {min(out.matched_weight):.4g}",
        flush=True,
    )
    assert abs(data.e_tot - row["scf"]) < 1e-8
    assert report.nconfigs == row["original"]
    assert np.min(report.fraction[report.roots]) >= CASES[name][1] - 1.0e-12
    return err, out


def replay(names, backend, mode):
    payload = json.loads(DATA.read_text())
    assert payload["revision"] == ref.REVISION
    cases = payload[mode]
    cache = {}
    stats = []
    partial = []
    for name in names or cases:
        geom = other.params(CASES[name][0])[0]
        if geom not in cache:
            cache[geom] = ref._native(geom)
        row = cases[name]
        err, out = compare(cache[geom], name, row, backend, mode)
        if mode == "original":
            # The upstream loop scans only the first ndsp entries of a
            # CSF-length mask. Turning off promotion is equivalent only
            # when this prefix adds no extra configurations. Keep these
            # dimensions separate from the agreement statistics.
            dcsf = {
                "h2co_s": 4,
                "h2co_s_ddci2": 4,
                "h2co_t_short": 3,
                "h2co_t_short_tight": 3,
            }.get(name, 0)
            if dcsf:
                assert row["ncsf"] - out.ncsf == dcsf
                assert out.ncsf < row["ncsf"] < payload["all_flags"][name]["ncsf"]
                partial.append(name)
                continue
        assert out.ncsf == row["ncsf"] and len(out.configs) == row["retained"]
        assert err["e_ref"] < 1e-9 and err["e_tot"] < 1e-9
        assert err["f"] < 1e-7 and err["mu"] < 1e-7
        stats.append(err)
    if stats:
        print(
            len(stats), "calculations", {k: max(t[k] for t in stats) for k in stats[0]}
        )
    if partial:
        print(
            "Partial promotions in the original build, not counted as matches", partial
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--inputs", type=Path)
    group.add_argument("--extract", type=Path, nargs=2)
    p.add_argument("--case", action="append", choices=CASES)
    p.add_argument("--gpu", action="store_true")
    p.add_argument(
        "--mode", choices=("all_flags", "bare", "original"), default="all_flags"
    )
    args = p.parse_args()
    if args.inputs:
        for name in args.case or CASES:
            folder = args.inputs / name
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "calc.inp").write_text(template(name))
    elif args.extract:
        original, adjusted = args.extract
        rows = {name: extract(original / name, name) for name in CASES}
        full = {
            name: extract(adjusted / name, name) for name in CASES if CASES[name][2]
        }
        bare = {name: row for name, row in rows.items() if not CASES[name][2]}
        raw = {name: row for name, row in rows.items() if CASES[name][2]}
        payload = dict(
            revision=ref.REVISION,
            epshij=1e-12,
            ref_tol=1e-10,
            bare=bare,
            original=raw,
            all_flags=full,
        )
        DATA.write_text(json.dumps(payload, indent=2) + "\n")
    else:
        replay(args.case, "gpu" if args.gpu else "cpu", args.mode)
