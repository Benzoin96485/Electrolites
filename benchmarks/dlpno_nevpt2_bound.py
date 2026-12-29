"""Variational lower bound on class H with local fitting and Fock screening.

For the fixed-orbital RIJK water tests, compare both sources in each
retained PNO space and apply the bound to the projected energy only.
Run with --suite water81 --memory 8500 on a node with ample host RAM.
"""

import argparse

import numpy as np
from pyscf import df, fci, lib
from scipy.spatial.distance import cdist, pdist

from electrolites._nevpt2_domains import Exchange, ReferenceExchange
from electrolites.dlpno_nevpt2 import canonical_ri_limit, dlpno_nevpt2

if __package__:
    from . import dlpno_nevpt2_presets as archive
else:
    import dlpno_nevpt2_presets as archive


def check_reference(mc, result, nfrozen):
    """Check the control geometry, metrics and fragment populations."""
    mol = mc.mol
    units = mol.natm // 3
    if not (
        mol.charge == mol.spin == 0
        and nfrozen == units
        and mol.nao == 24 * units
        and mol.nelectron == 10 * units - 2
        and mc.nelecas == (1, 1)
    ):
        raise ValueError("expected neutral singlet methylene and water fragments")
    xyz = mol.atom_coords(unit="Angstrom")
    fragments = np.arange(mol.natm) // 3
    distances = cdist(xyz, xyz)
    closest = distances[fragments[:, None] != fragments].min()
    heavy = pdist(xyz[::3]).min()
    s = mol.intor_symmetric("int1e_ovlp")
    aux = df.addons.make_auxmol(mol, archive.JK_AUX)
    ao_low = np.linalg.eigvalsh(s)[0]
    aux_low = np.linalg.eigvalsh(aux.intor_symmetric("int2c2e"))[0]

    def population(c):
        return (c * (s @ c)).reshape(units, 24, -1).sum(axis=1)

    frozen = population(mc.mo_coeff[:, :nfrozen]).sum(axis=1)
    active = population(mc.mo_coeff[:, mc.ncore : mc.ncore + mc.ncas])[0]
    localized = population(result.localized)
    counts = np.bincount(localized.argmax(axis=0), minlength=units)
    if not (
        closest > 3
        and heavy > 4.9
        and ao_low > 0.02
        and aux_low > 1e-6
        and np.max(abs(frozen - 1)) < 1e-4
        and min(active) > 0.95
        and min(localized.max(axis=0)) > 0.99
        and counts[0] == 2
        and (counts[1:] == 4).all()
    ):
        raise ArithmeticError("unexpected reference geometry, metric or population")
    return dict(
        min_distance=float(closest),
        min_heavy_distance=float(heavy),
        min_overlap=float(ao_low),
        min_aux_metric=float(aux_low),
        max_frozen_error=float(np.max(abs(frozen - 1))),
        active_populations=active.tolist(),
        min_localized_population=float(localized.max(axis=0).min()),
    )


def projected_fock(mc, result):
    """Build the inactive and external Fock matrices from the CAS density."""
    core = mc.mo_coeff[:, : mc.ncore]
    act = mc.mo_coeff[:, mc.ncore : mc.ncore + mc.ncas]
    vir = mc.mo_coeff[:, mc.ncore + mc.ncas :]
    dm = fci.direct_spin1.make_rdm1(mc.ci, mc.ncas, mc.nelecas)
    occ, u = np.linalg.eigh(dm)
    density = lib.tag_array(
        2 * core @ core.T + act @ dm @ act.T,
        mo_coeff=np.column_stack([core, act @ u]),
        mo_occ=np.r_[np.full(mc.ncore, 2.0), occ],
    )
    f = mc.get_hcore() + mc.get_veff(mc.mol, density)
    fv = vir.T @ f @ vir
    fc = result.localized.T @ f @ result.localized
    if not np.allclose(fc, result.fock_core, rtol=0, atol=1e-10):
        raise ArithmeticError("recomputed inactive Fock matrix disagrees")
    return fc, fv


def operators(mc, result, t_cut_fock):
    """Return a lower bound g for A and upper bound d for ||A' - A||."""
    fc, fv = projected_fock(mc, result)
    g = 2 * (np.linalg.eigvalsh(fv).min() - np.linalg.eigvalsh(fc).max())
    dropped = np.where(abs(fc) < t_cut_fock, fc, 0)
    np.fill_diagonal(dropped, 0.0)
    d = 2 * np.linalg.norm(dropped, ord=np.inf)
    if not g > d:
        raise ArithmeticError("inconclusive lower bound on screened Dyall operator")
    return float(g), float(d)


def source_change(mc, result, t_cut_mkn):
    """Evaluate the RI change in the projected, spin-adapted H source."""
    c = result.localized
    nc = c.shape[1]
    a = mc.mo_coeff[:, mc.ncore : mc.ncore + mc.ncas]
    v = mc.mo_coeff[:, mc.ncore + mc.ncas :]
    s = mc.mol.intor_symmetric("int1e_ovlp")
    # Recompute the local source with a dense, raw three-index table.
    # The other source uses the supplied globally whitened factors.
    local = Exchange(
        mc.mol,
        s,
        np.column_stack([c, a]),
        nc,
        archive.JK_AUX,
        t_cut_mkn,
        mc.max_memory / 2,
    )
    full = ReferenceExchange(mc.with_df, c, nc, mc.max_memory / 2)
    squared = 0.0
    covered = 0
    for (i, j), (_, rank) in result.ranks["H"].items():
        if not rank:
            continue
        p = result.spaces["H", (i, j)]
        if p.shape[1] != rank or np.max(abs(p.T @ p - np.eye(rank))) > 1e-9:
            raise ValueError("unexpected PNO basis")
        ext = v @ p
        # Default diagonal PAO and auxiliary domains also include actives.
        keys = (i, j) if i != j else (i, nc)
        delta = local([i], [j], ext, keys) - full([i], [j], ext, keys)
        k = delta[0, 0]
        # Direct plus exchange, summing the two orders of distinct holes.
        squared += (2 - (i == j)) * np.sum(k * (2 * k - k.T))
        covered += rank**2
    if not covered:
        raise ArithmeticError("no retained H amplitudes")
    return float(np.sqrt(squared)), covered


def check_bound(
    mc, full_h, nfrozen, preset="NormalPNO", t_cut_mkn=1e-3, *, check=False
):
    cutoff = 1e-5
    result = dlpno_nevpt2(
        mc,
        nfrozen=nfrozen,
        preset=preset,
        t_cut_mkn=t_cut_mkn,
        t_cut_fock=cutoff,
        return_spaces=True,
    )
    g, d = operators(mc, result, cutoff)
    delta, entries = source_change(mc, result, t_cut_mkn)
    floor = -((np.sqrt(-full_h) + delta / np.sqrt(g)) ** 2) / (1 - d / g)
    # Cauchy-Schwarz also bounds the error of using b^T x before the
    # projected linear equations have converged, via the actual residual.
    margin = np.sqrt(-floor / (g - d)) * result.residuals["H"]
    projected = result.projected["H"]
    if not projected >= floor - margin - 1e-10:
        raise ArithmeticError("projected H violates the variational lower bound")
    out = dict(
        g=g,
        d=d,
        source_change=delta,
        packed_entries=entries,
        floor=float(floor),
        residual_margin=float(margin),
        projected=projected,
        pno_tail=result.pno_tail["H"],
        dipole_tail=result.dipole_tail["H"],
        total_h=result.e_class["H"],
        diagonal_additions=len(result.diagonal_pao_additions),
        zero_rank=len(result.zero_rank_h),
    )
    if check:
        out.update(check_reference(mc, result, nfrozen))
    return out


def batched_fit(mol):
    """Limit GPU4PySCF's expanded three-centre buffers on a 40 GB device."""
    import cupy as cp
    from gpu4pyscf.mp import dfmp2_addons as integrals
    from electrolites.casscf_gpu import GPUDF

    class Fit(GPUDF):
        def lmo(self, c1, c2):
            opt, metric = self._build()
            left = cp.asarray(c1, dtype=cp.float64)
            right = cp.asarray(c2, dtype=cp.float64)
            out = cp.empty((left.shape[1], right.shape[1], self.auxmol.nao_cart()))
            raw = integrals.get_j3c_ovl_gpu_bdiv(
                self, opt, [left], [right], [out], aux_batch_size=512
            )
            return integrals.decompose_j3c_gpu(self, metric, raw)[0]

    return Fit(mol, archive.JK_AUX)


def main(suite, memory, gpu):
    for label, case in archive.load_archive(suite).items():
        mc = archive.reference(case, memory)
        nf = case["nfrozen"]
        if gpu:
            from electrolites.fic_nevpt2_gpu import FICNEVPT2

            full = FICNEVPT2(mc, nfrozen=nf, density_fit=True, auxbasis=archive.JK_AUX)
            full._gdf = batched_fit(mc.mol)
            full.h_class = "blocks"
            full.h_block_size = 8
            full.kernel()
        else:
            full = canonical_ri_limit(mc, nfrozen=nf)
        ref = case["results"]["FIC"]
        errors = {k: full.e_class[k] - ref["terms"][k] for k in "ABCDEFGH"}
        print(label, "full E2", full.e_corr, "class errors", errors, flush=True)
        if not max(map(abs, errors.values())) < 1e-8:
            raise ArithmeticError("inconsistent canonical control")
        bound = check_bound(mc, full.e_class["H"], nf, check=True)
        observed = case["results"]["Default"]["screen"]["H"]["projected"]
        print(label, "ORCA projected H minus bound", observed - bound["floor"])
        print(label, bound, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["water", "water81"], default="water")
    parser.add_argument("--memory", type=int, default=4000)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    main(args.suite, args.memory, args.gpu)
