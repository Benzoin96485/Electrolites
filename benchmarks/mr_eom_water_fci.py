"""Frozen-orbital FCI controls for the MR-EOM water root test.

The CPU 6-31G calculation is small. The def2-SVP CUDA runs use 80 GB
devices, one at a time. See docs/M5_MR_EOM_NEWTON.md for instructions.
"""

import argparse
import json
from math import comb
from pathlib import Path
from time import perf_counter

import numpy as np
from pyscf import ao2mo, fci, mcscf
from pyscf.fci import cistring

from benchmarks import mr_eom_spatial as spatial, mr_eom_traces as traces
from electrolites import mr_eom
from electrolites.mrci import _internal_matrix

DATA = spatial.DATA.with_name("mr_eom_water_fci.npz")


def reference(basis):
    if basis == "def2-SVP":
        key = "H2O_def2-SVP"
        return spatial.reference(
            key, json.loads(spatial.DATA.read_text())["systems"][key]
        )
    if basis == "6-31G":
        return traces.reference(
            "H2O", json.loads(traces.DATA.read_text())["systems"]["H2O"]
        )
    raise ValueError(basis)


def integrals(mc):
    """PySCF CASCI in all MOs except the frozen oxygen 1s."""
    n = mc.mo_coeff.shape[1] - 1
    full = mcscf.CASCI(mc._scf, n, 8)
    full.mo_coeff = mc.mo_coeff
    h, e = full.get_h1eff()
    eri = full.get_h2eff()
    energy, h1, w = mr_eom._integrals(mc, 1, algebra="spatial")
    np.testing.assert_allclose(e, energy, atol=1e-12, rtol=0)
    np.testing.assert_allclose(h, h1, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        ao2mo.restore(1, eri, n), w.transpose(0, 2, 1, 3), atol=1e-12, rtol=0
    )
    return e, h, eri


def _initial(h, eri, space, nr):
    """Spin-resolved CIS seeds spanning all orbital symmetries."""
    n = len(h)
    na = comb(n, 4)
    if space == "ms1":
        # Independent spin-flip CIS. The first few strings alone can
        # all have the same molecular reflection label.
        codes = np.array(
            [
                (15 | (1 << a)) | ((15 ^ (1 << i)) << n)
                for i in range(4)
                for a in range(4, n)
            ],
            dtype=np.uint64,
        )
        ia = cistring.strs2addr(n, 5, (codes & ((1 << n) - 1)).astype(np.int64))
        ib = cistring.strs2addr(n, 3, (codes >> n).astype(np.int64))
        hp = _internal_matrix(codes, n, h, ao2mo.restore(1, eri, n))
        _, vec = np.linalg.eigh(hp.toarray())
        x = np.zeros((nr, comb(n, 5), comb(n, 3)))
        x[:, ia, ib] = vec[:, :nr].T
        return x
    odd = space == "odd"
    masks = [15 ^ (1 << i) ^ (1 << a) for i in range(4) for a in range(4, n)]
    ia = cistring.strs2addr(n, 4, np.array(masks, dtype=np.int64))
    codes = np.array(
        [15 | (15 << n)]
        + [z | (15 << n) for z in masks]
        + [15 | (z << n) for z in masks],
        dtype=np.uint64,
    )
    hp = _internal_matrix(codes, n, h, ao2mo.restore(1, eri, n))
    m = len(ia)
    u = np.zeros((1 + 2 * m, 1 + m))
    u[0, 0] = 1
    u[1 : 1 + m, 1:] = np.eye(m) / np.sqrt(2.0)
    u[1 + m :, 1:] = (-1 if odd else 1) * u[1 : 1 + m, 1:]
    if odd:
        u = u[:, 1:]
    _, vec = np.linalg.eigh(u.T @ hp @ u)
    t = (u @ vec[:, :nr]).T
    x = np.zeros((nr, na, na))
    x[:, 0, 0] = t[:, 0]
    x[:, ia, 0] = t[:, 1 : 1 + m]
    x[:, 0, ia] = t[:, 1 + m :]
    return x


def _solver(mol, space, device):
    if device == "cpu":
        if space == "odd":
            raise ValueError("Use ms1 for the CPU triplet control")
        return (fci.direct_spin1 if space == "ms1" else fci.direct_spin0).FCISolver(mol)
    from electrolites import fci_gpu

    if space == "ms1":
        return fci_gpu.FCISolver(mol)

    class SpinExchange(fci_gpu.FCISolver):
        """Keep the exchange parity of alpha/beta strings during Davidson."""

        def eig(self, op, x0=None, precond=None, **kwargs):
            if not getattr(op, "_device", False):
                raise RuntimeError("Expected the CUDA FCI action")
            na = comb(self.norb, 4)
            phase = 1 if space == "even" else -1

            def project(x):
                y = x.reshape(na, na)
                return ((y + phase * y.T) * 0.5).ravel()

            def action(x):
                return project(op(project(x)))

            action._device = True
            diag = self._hdiag_dev.reshape(na, na)
            self._hdiag_dev = ((diag + diag.T) * 0.5).ravel()
            return super().eig(action, x0, precond, **kwargs)

    return SpinExchange(mol)


def spin_square(ci, n, ne):
    """Evaluate <S²> from ||S+ C||² without a many-body S² matrix."""
    a, b = ne
    ms = (a - b) / 2
    create = cistring.gen_cre_str_index(range(n), a)
    remove = cistring.gen_des_str_index(range(n), b)
    up = np.zeros((comb(n, a + 1), comb(n, b - 1)))
    for p in range(n):
        i, j = np.where(create[:, :, 0] == p)
        k, index = np.where(remove[:, :, 1] == p)
        ia, sa = create[i, j, 2:].T
        ib, sb = remove[k, index, 2:].T
        # The overall sign of the beta removal drops out of the norm.
        for start in range(0, len(i), 512):
            s = slice(start, start + 512)
            up[np.ix_(ia[s], ib)] += ci[np.ix_(i[s], k)] * sa[s, None] * sb
    return float(np.linalg.norm(up) ** 2 + ms * (ms + 1))


def reflection(mc):
    """Symmetry labels for the two oriented water molecules (yz plane)."""
    signs = {
        "": 1,
        "x": -1,
        "y": 1,
        "z": 1,
        "xy": -1,
        "yz": 1,
        "z^2": 1,
        "xz": -1,
        "x2-y2": 1,
    }
    c = mc.mo_coeff
    mol = mc.mol
    np.testing.assert_allclose(mol.atom_coords()[:, 0], 0, atol=1e-10)
    parity = np.array([signs[t] for *_, t in mol.ao_labels(fmt=False)])
    matrix = c.T @ mol.intor_symmetric("int1e_ovlp") @ (parity[:, None] * c)
    labels = np.sign(np.diag(matrix))
    # The common 6-31G frame has off-diagonal reflection elements up
    # to 1.53e-6. These signs are labels only, never a projector.
    np.testing.assert_allclose(np.diag(matrix), labels, rtol=0, atol=1e-9)
    np.testing.assert_allclose(matrix, np.diag(labels), rtol=0, atol=2e-6)
    return labels[1:]


def selected(n, spin):
    codes, _, _, _ = mr_eom.project(
        n, 3, 5, 4 + spin, 4 - spin, mr_eom._CLASSES["U"], 14000
    )
    return codes


def summarize(mc, space, energies, vectors, errors):
    """Save only the U-space components for bare CI character comparisons."""
    ms = int(space == "ms1")
    ne = (4 + ms, 4 - ms)
    n = mc.mo_coeff.shape[1] - 1
    labels = reflection(mc)
    alpha, beta = (
        np.prod(labels[cistring.gen_occslst(range(n), k)], axis=1) for k in ne
    )
    s2, ref, parity, projected = [], [], [], []
    codes = selected(n, ms)
    mask = (1 << n) - 1
    rows = cistring.strs2addr(n, ne[0], (codes & mask).astype(np.int64))
    cols = cistring.strs2addr(n, ne[1], (codes >> n).astype(np.int64))
    for x in vectors:
        np.testing.assert_allclose(np.linalg.norm(x), 1, rtol=0, atol=2e-10)
        s2.append(spin_square(x, n, ne))
        parity.append(np.einsum("ij,ij,i,j", x, x, alpha, beta))
        ref.append(x[0, 0] ** 2 if ms else np.sum(x[:2, :2] ** 2))
        y = x[rows, cols]
        projected.append(y if y[np.argmax(abs(y))] >= 0 else -y)
    np.testing.assert_allclose(s2, 0 if space == "even" else 2, atol=1e-7, rtol=0)
    np.testing.assert_allclose(np.abs(parity), 1, atol=1e-7, rtol=0)
    np.testing.assert_array_less(errors, 1e-6)
    return dict(
        energy=np.asarray(energies),
        s2=np.array(s2),
        ref=np.array(ref),
        parity=np.array(parity),
        error=np.asarray(errors),
        codes=codes,
        ci=np.stack(projected),
    )


def solve(basis, space, nroots, device, host_check=False, *, observe=None):
    mc = reference(basis)
    constant, h, eri = integrals(mc)
    n = len(h)
    ms = int(space == "ms1")
    ne = (4 + ms, 4 - ms)
    sol = _solver(mc.mol, space, device)
    sol.norb = n
    sol.spin = 2 * ms
    sol.max_space = 13
    sol.max_cycle = 120
    sol.max_memory = 36000
    sol.pspace_size = 0
    sol.conv_tol = 1e-12
    sol.conv_tol_residual = 3e-7
    sol.lindep = 1e-20
    sol.nroots = nroots
    start = perf_counter()
    init = _initial(h, eri, space, nroots)
    print(basis, space, device, init.shape, flush=True)
    energies, vec = sol.kernel(h, eri, n, ne, ecore=constant, ci0=list(init))
    if not np.all(sol.converged):
        raise RuntimeError(f"Unconverged FCI: {sol.converged}")
    del init
    print("FCI seconds", round(perf_counter() - start, 3), flush=True)
    energies = np.atleast_1d(energies)
    vectors = [vec] if nroots == 1 else vec
    # Apply the unprojected Hamiltonian to the full vectors.
    raw = fci.direct_spin1.absorb_h1e(h, eri, n, ne, 0.5)
    action = (
        fci.direct_spin1.contract_2e
        if device == "cpu" or host_check
        else sol.contract_2e
    )
    errors = []
    for e, x in zip(energies, vectors, strict=True):
        y = action(raw, x, n, ne).reshape(x.shape)
        errors.append(np.linalg.norm(y + (constant - e) * x))
        print("E", e, "unprojected norm", errors[-1], flush=True)
    data = summarize(mc, space, energies, vectors, errors)
    if observe is not None:
        observe(vectors)
    return data


def load(basis, space):
    prefix = basis + "_" + space + "_"
    with np.load(DATA) as f:
        return {key[len(prefix) :]: f[key] for key in f.files if key.startswith(prefix)}


def assemble(folder, dest):
    """Pack the six independent controls after cross-checking both triplet paths."""
    store = {}
    for basis in ("6-31G", "def2-SVP"):
        table = {}
        n = reference(basis).mo_coeff.shape[1] - 1
        for space in ("even", "odd", "ms1"):
            key = basis + "_" + space
            with np.load(folder / (key + ".npz")) as record:
                rec = table[space] = dict(record)
            if rec["energy"].shape != (3,) or not np.all(np.diff(rec["energy"]) > 0):
                raise ValueError("Expected three ordered FCI roots per sector")
            np.testing.assert_array_less(rec["error"], 1e-6)
            np.testing.assert_allclose(
                rec["s2"], 0 if space == "even" else 2, rtol=0, atol=1e-7
            )
            np.testing.assert_array_equal(
                rec["codes"], selected(n, int(space == "ms1"))
            )
            norm = np.sum(rec["ci"] ** 2, axis=1)
            if not np.all((norm >= rec["ref"] - 1e-10) & (norm <= 1 + 1e-10)):
                raise ValueError("Inconsistent EOM-space or reference weight")
            for k, val in rec.items():
                store[key + "_" + k] = val
        for name, tol in (("energy", 1e-9), ("ref", 3e-6), ("parity", 1e-7)):
            np.testing.assert_allclose(
                table["odd"][name], table["ms1"][name], atol=tol, rtol=0
            )
        print(
            basis,
            "maximum triplet difference",
            np.max(abs(table["odd"]["energy"] - table["ms1"]["energy"])),
        )
    np.savez_compressed(dest, **store)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basis", choices=("6-31G", "def2-SVP"), default="6-31G")
    parser.add_argument("--space", choices=("even", "odd", "ms1"), default="even")
    parser.add_argument("--roots", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--host-check", action="store_true")
    parser.add_argument("--save", type=Path)
    parser.add_argument("--assemble", type=Path, metavar="DIR")
    args = parser.parse_args()
    if args.assemble:
        assemble(args.assemble, args.save or DATA)
        return
    n = args.roots or 3
    data = solve(args.basis, args.space, n, args.device, args.host_check)
    print(
        "S^2",
        data["s2"],
        "reference weights",
        data["ref"],
        "reflection",
        data["parity"],
    )
    if args.save:
        np.savez_compressed(args.save, **data)
    else:
        ref = load(args.basis, args.space)
        if n > len(ref["energy"]):
            raise ValueError("For extra roots use --save to keep an independent record")
        np.testing.assert_allclose(data["energy"], ref["energy"][:n], atol=1e-9, rtol=0)
        np.testing.assert_allclose(data["ref"], ref["ref"][:n], atol=3e-6, rtol=0)
        np.testing.assert_array_equal(data["codes"], ref["codes"])
        np.testing.assert_allclose(data["ci"], ref["ci"][:n], atol=3e-5, rtol=0)


if __name__ == "__main__":
    main()
