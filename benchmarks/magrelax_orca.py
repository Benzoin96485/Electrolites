"""Record ORCA 7.0.0 MAGRELAX controls in a new scratch directory.

Run with ORCA_PATH pointing to the ORCA bin directory and ORCA on PATH.
No ORCA dependencies for reading the small regression archive. The binary
matrix layout here is specific to the Linux x86-64 build. Only run on
new files created by this benchmark.
"""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess

import numpy as np

CM = 219474.6313705
SPIN = np.array([[[0, .5], [.5, 0]], [[0, .5j], [-.5j, 0]], [[-.5, 0], [0, .5]]])
OPS = ("sx", "sy", "sz", "lx", "ly", "lz")
MOL = {
    "nh2": (0, 2, 3, 3, 3, "N 0 0 0\nH .06 .785 -.599\nH 0 -.84 -.58"),
    "ch2": (0, 3, 2, 3, 3, "C 0 0 0\nH 0 .997 -.457\nH 0 -1.06 -.437"),
    "h2o2plus": (2, 3, 4, 4, 5, "O 0 0 0\nH 0 .997 -.457\nH 0 -1.06 -.437"),
}
ARCHIVE = Path(__file__).parent / "data" / "magrelax_orca7.json"


def decks(name):
    charge, mult, nel, norb, roots, geom = MOL[name]
    xyz = f"*xyz {charge} {mult}\n{geom}\n*\n"
    return "! HF Freq NoRI NoSym TightSCF def2-SVP\n" + xyz, f"""! def2-SVP NoRI NoSym TightSCF
%casscf
 nel {nel}
 norb {norb}
 mult {mult}
 nroots {roots}
 maxiter 100
 projectHSOC true
 projectedstates {mult}
 rel
  dosoc true
  domagrelax true
 end
end
%qgprop
 mode deriv
 coordstype enwnormal
 stepsize 0.00005
 hessian "freq.hess"
 derhsoc true
end
%magrelax
 magfld 0.123, 0.056, 0.31
 hessian "freq.hess"
 temperature 20, 300, 70
 degenThresh 0.001
 doRaman false
 gridMax 6000
 gridMin 0
 nGrid 500
 keepData true
end
""" + xyz


def _run(folder, module, argument, stem):
    path = Path(os.environ["ORCA_PATH"]).resolve() / module
    with (folder / (stem + ".out")).open("w") as out:
        ret = subprocess.run([str(path), argument], cwd=folder, stdout=out, stderr=subprocess.STDOUT)
    text = (folder / (stem + ".out")).read_text(errors="replace")
    if ret.returncode:
        raise RuntimeError(f"{module} failed in {folder}\n{text[-500:]}")
    return text


def _table(text, tag, count):
    lines = text.split(tag)[1].splitlines()[1:1+count]
    return [[float(t) for t in line.split()] for line in lines]


def _data(folder, name):
    return folder / ("mr.soc" + name + ".magrelax")


def _read(folder):
    n = struct.unpack("<7i", _data(folder, "inpdim").read_bytes())[-1]

    def mat(name):
        return np.fromfile(_data(folder, name), "<f8", offset=24).reshape(n, n)

    def op(name):
        values = np.loadtxt(_data(folder, name), skiprows=int(name == "der"))
        return (values[:, 0]+1j*values[:, 1]).reshape(-1, n, n)

    return mat("inpr") + 1j*mat("inpc"), op("der"), np.stack([op(k)[0] for k in OPS])


def _write(folder, h, v, ops):
    n = len(h)
    _data(folder, "inpdim").write_bytes(struct.pack("<7i", 4, 0, 1, 0, 1, 0, n))
    for a, key in ((h.real, "inpr"), (h.imag, "inpc")):
        _data(folder, key).write_bytes(struct.pack("<3q", 8, n, n) + a.astype("<f8").tobytes())

    def put(k, a, header=""):
        values = np.column_stack((a.real.ravel(), a.imag.ravel()))
        np.savetxt(_data(folder, k), values, header=header, comments="", fmt="%+.16e")

    put("der", v, f"{len(v)} {n*n}")
    for key, a in zip(OPS, ops, strict=True):
        put(key, a)


def _input(folder, *, field=(0, 0, 0), temp=(1, 61, 15), intervals=0, lower=1):
    records = ["none", "freq.hess", " ".join(map(str, temp)), " ".join(map(str, field)),
               f"1 {int(intervals > 0)} 1 1", "0.001", f"300 {lower} {intervals or 400}", "10"]
    comments = ("InputFile", "Hessfile", "templist", "magfld", "ratemodes",
                "degenThresh", "gridmax", "gamma")
    body = "".join(f"{value} #DMAGRELAXINP {label}\n" for value, label in zip(records, comments))
    (folder/"mr.magrelaxinp").write_text(body + "-1 #DMAGRELAXINP Coord List\n"*2048)


def _copy(source, target):
    target.mkdir()
    for file in [source/"freq.hess", source/"mr.magrelaxinp", *source.glob("mr.soc*.magrelax")]:
        shutil.copyfile(file, target/file.name)


def _splitting(text):
    return float(re.search(r"lowest-state splitting (\S+)", text)[1])


def molecular(root, name):
    source = root/name
    source.mkdir()
    for stem, inp in zip(["freq", "mr"], decks(name)):
        (source/(stem + ".inp")).write_text(inp)
        try:
            raw = _run(source, "orca", stem+".inp", stem)
        except RuntimeError:
            # Some installations propagate the failing driver's status.
            raw = (source/(stem+".out")).read_text(errors="replace")
            if stem != "mr" or "Hermiticity defect in Lx" not in raw:
                raise
    layout = re.search(r"Program Version +([0-9.]+)", raw)
    defect = re.search(r"Hermiticity defect in Lx = (\S+) \(tol (\S+)\)", raw)
    if not defect or not layout:
        raise RuntimeError(f"inspect {source}/mr.out, the expected 7.0.0 diagnostic changed")
    h, v, ops = _read(source)
    matrices = (h, v, ops)
    herm = [(x + x.swapaxes(-1, -2).conj())*.5 for x in matrices]
    target = root/(name+"_hermitian")
    _copy(source, target)
    _write(target, *herm)
    clean = _run(target, "orca_magrelax", "mr", "clean")
    block = raw.split("Effective Hamiltonian from projected relativistic states")
    real = block[1].split("Real part:")[1].strip().splitlines()[1:len(h)+1] if len(block) > 1 else []
    defect_in_spin = ops[0] @ ops[1] - ops[1] @ ops[0] - 1j*ops[2]
    lines = (source / "freq.hess").read_text().splitlines()
    j = lines.index("$vibrational_frequencies") + 8
    result = {
        "nu": [float(row.split()[1]) for row in lines[j:j+len(v)]],
        "matrices": [[x.real.tolist(), x.imag.tolist()] for x in matrices],
        "version": layout[1], "defect_lx": float(defect[1]), "tolerance": float(defect[2]),
        "max_correction_h_v_ops": [float(np.max(abs(x-y))) for x, y in zip(matrices, herm)],
        "projection_norms": [float(x) for x in re.findall(
            r"Norm of projected state \d+ of the effective Hamiltonian: +(\S+)", raw)[:len(h)]],
        "printed_h_real": [[float(x) for x in row.split()[1:]] for row in real],
        "h_row_norm_cm": (np.linalg.norm(h, axis=1)*CM).tolist(),
        "v_max_by_column": np.max(abs(v), axis=(0, 1)).tolist(),
        "sz_diagonal": ops[2].diagonal().real.tolist(),
        "commutator_error": float(np.linalg.norm(defect_in_spin)),
        "rates": [row[:2] for row in _table(clean, "Gap rate (s^-1)", 5)],
    }
    if name == "nh2":
        result["fields"] = []
        for j, b in enumerate(((0, 0, 1), (0, 0, -1), (0, 0, 0), (1, 0, 0), (0, 1, 0))):
            dest = root/f"native_{j}"
            _copy(target, dest)
            _input(dest, field=b)
            result["fields"].append([*b, _splitting(_run(dest, "orca_magrelax", "mr", "field"))])
    return result


def _synthetic(root, name, e, nu, v, *, ops=None, **kwargs):
    dest = root/name
    dest.mkdir()
    lines = (root/"nh2"/"freq.hess").read_text().splitlines()
    start = lines.index("$vibrational_frequencies") + 2
    for j, w in enumerate(nu, 6):
        lines[start+j] = f"{j:5d}     {w:23.16f}"
    (dest/"freq.hess").write_text("\n".join(lines)+"\n")
    if ops is None:
        ops = np.zeros((6, len(e), len(e)), complex)
    deriv = v * np.sqrt(2*np.asarray(nu)/CM)[:, None, None]/CM
    _write(dest, np.diag(e)/CM, deriv, ops)
    _input(dest, **kwargs)
    return _run(dest, "orca_magrelax", "mr", "result")


def system(n):
    rng = np.random.default_rng(n)
    a = rng.normal(size=(3, n, n)) + 1j*rng.normal(size=(3, n, n))
    return [0, 6.3, 22, 28, 39, 44][:n], [10., 25., 40.], .04*(a+a.conj().transpose(0, 2, 1))


def record(root):
    root.mkdir(parents=True)
    data = {"native": {name: molecular(root, name) for name in MOL}}
    fields = []
    for j, (spin, orbital, field) in enumerate((
            (1, 0, (0, 0, 1)), (1, 0, (1, 0, 0)), (1, 0, (0, 1, 0)),
            (1, 0, (0, 0, 10)), (0, 1, (0, 0, 1)), (1, 1, (0, 0, 1)),
            (1, 0, (0, 0, -1)), (1, 0, (0, 0, 100)))):
        ops = np.concatenate([spin*SPIN, orbital*SPIN])
        text = _synthetic(root, f"field_{j}", [0., 0.], [10., 25., 40.], .01*SPIN,
                          ops=ops, field=field)
        fields.append([spin, orbital, *field, _splitting(text)])
    data["fields"] = fields
    net = {}
    for n in [2, 3, 4, 6]:
        text = _synthetic(root, f"n{n}", *system(n), intervals=400)
        net[str(n)] = _table(text, "Orbach-only", 5)
    data["networks"] = net
    v = np.zeros((3, 3, 3))
    v[0, 0, 2] = v[0, 2, 0] = v[1, 1, 2] = v[1, 2, 1] = .01
    cold = _synthetic(root, "cold", [0., 0., 100.], [100., 100., 120.], v, temp=(1, 10, 1))
    data["activated"] = _table(cold, "Gap rate (s^-1)", 10)
    v = np.zeros((3, 2, 2))
    v[0, 0, 1] = v[0, 1, 0] = .01
    v[1, 1, 1] = .2
    grid = {}
    for n in [400, 2000, 10000, 100000]:
        both = []
        for j, p in enumerate(([0, 1, 2], [1, 0, 2])):
            text = _synthetic(root, f"grid_{n}_{j}", [0., 15.], np.array([10, 25, 40])[p],
                              v[p], intervals=n)
            both.append(_table(text, "Orbach-only", 5)[-1][2])
        grid[str(n)] = both
    data["raman_61K"] = grid
    (root/ARCHIVE.name).write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory on scratch")
    record(parser.parse_args().output.resolve())
