"""Standalone DLPNO-MP2 (``electrolites.dlpno_mp2``; roadmap M1 first-queue
item 4):

1. canonical limit (every threshold off): closed shell = PySCF DF-RMP2
   (water/cc-pVDZ, cc-pVDZ-RI, frozen core), open shell = the semicanonical
   doubles of PySCF's UCCSD first-order amplitudes on the ROHF determinant
   plus the semicanonical singles ``sum t1 f`` (CH3/cc-pVDZ), both to 1e-8;
   the UHF -> QRO route runs;
2. the call path: CCSD, the CC PNOs and the triples are patched to raise,
   and the run still completes;
3. the energy decomposition (iterative LMP2 + crude-eliminated pairs +
   dipole distant pairs + PNO truncation); a water dimer at 9 A has a
   nonzero dipole term and stays within 2e-6 of canonical;
4. thresholds against canonical DF-MP2 on alanine dipeptide/def2-SVP
   (22 atoms, RHF) and the Ni dithiolene anion/def2-SVP (21 atoms, ROHF
   doublet; canonical = semicanonical doubles + singles): Loose, Normal,
   Tight errors shrink, Tight recovers > 99.9 %;
5. the RHF gradient (level 'mp2') against central differences of the same
   energy at two step sizes (canonical-limit thresholds).

    python tests/test_dlpno_mp2.py
"""
import os
import sys
import time
from contextlib import contextmanager

import numpy as np

import electrolites
electrolites.enable('dlpno_mp2')

from pyscf import gto, scf, cc, lib, mp                         # noqa: E402
from pyscf.data import elements                                 # noqa: E402
from electrolites.dlpno_mp2 import DLPNO_MP2                    # noqa: E402

MOLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..',
                    'benchmarks', 'molecules', '')
FULL = dict(T_CUT_PNO=0., T_CUT_PNO_MP2=0., T_CUT_DO=0., T_CUT_MKN=0.,
            T_CUT_PAIRS=0., T_CUT_DO_IJ=-1., T_CUT_PRE=0., T_CUT_PAIRS_MP2=0.,
            MIN_PNOS=10000, E_CONVERGENCE=1e-10, R_CONVERGENCE=1e-9,
            T_CUT_DO_UV=-1.)
WATER = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'
CH3 = 'C 0 0 0; H 0 1.08 0; H 0.935 -0.54 0; H -0.935 -0.54 0'
fails = []


def report(label, ok, detail=''):
    if not ok:
        fails.append(label)
    print(f'  {"ok  " if ok else "FAIL"} {label:60s} {detail}', flush=True)


def canonical_rmp2(mf, aux):
    m = mp.dfmp2.DFMP2(mf, frozen=elements.chemcore(mf.mol))
    m.with_df.auxbasis = aux
    m.kernel()
    return m.e_corr


def canonical_romp2(mf, nc, aux, *, check_cc=False):
    """semicanonical doubles + singles of the ROHF determinant (PySCF)."""
    mu = scf.addons.convert_to_uhf(mf)
    F = mu.get_fock(dm=mu.make_rdm1())
    C, occ = np.array(mu.mo_coeff), np.array(mu.mo_occ)
    Cs = []
    for s in range(2):
        o = occ[s] > 0
        core = np.zeros_like(o)
        core[:nc] = True
        blocks = []
        for sel in (core, o & ~core, ~o):
            c = C[s][:, sel]
            w, U = np.linalg.eigh(c.T @ F[s] @ c)
            blocks.append(c @ U)
        Cs.append(np.hstack(blocks))
    mu.mo_coeff = np.array(Cs)
    mu.mo_occ = np.array([np.sort(occ[0])[::-1], np.sort(occ[1])[::-1]])
    # The large Ni check only needs (ia|jb). Building all CC integral
    # classes, in particular (ia|bc), dominated this MP2 regression.
    fock = [c.T @ f @ c for c, f in zip(Cs, F)]
    mu.mo_energy = np.array([np.diag(f) for f in fock])
    pt = mp.UMP2(mu, frozen=nc).density_fit(auxbasis=aux)
    # PySCF subtracts the entire process RSS, including the live DLPNO
    # solver and CUDA host allocations, from the MP2 workspace budget.
    pt.max_memory = max(pt.max_memory, lib.current_memory()[0] + 2048)
    e2, _ = pt.kernel(with_t2=False)
    e1 = 0.
    for f, e, n in zip(fock, mu.mo_energy, mu.mol.nelec):
        e1 += np.sum(f[nc:n, n:]**2 / (e[nc:n, None]-e[None, n:]))
    if check_cc:
        mycc = cc.UCCSD(mu, frozen=nc).density_fit(auxbasis=aux)
        eris = mycc.ao2mo()
        e_cc, (t1a, t1b), _ = mycc.init_amps(eris)
        na, nb = t1a.shape[0], t1b.shape[0]
        singles = (np.einsum('ia,ia', t1a, eris.focka[:na, na:])
                   + np.einsum('ia,ia', t1b, eris.fockb[:nb, nb:]))
        np.testing.assert_allclose((e2, e1), (e_cc, singles), atol=1e-10, rtol=0.)
    return e2, e1


@contextmanager
def no_cc():
    """Make every CC / triples stage raise."""
    from electrolites.dlpno import rhf, uhf
    names = ('lccsd_iterations', 'recompute_pnos', 'pno_integrals',
             'lccsd_t0', 'triples_sparsity', '_after_pno_ints', '_after_pnos')
    saved = []

    def boom(*a, **k):
        raise AssertionError('a CC / triples stage was called')
    for cls in {c for top in (rhf.DLPNO, uhf.UDLPNO) for c in top.__mro__}:
        for n in names:
            if n in vars(cls):
                saved.append((cls, n, vars(cls)[n]))
                setattr(cls, n, boom)
    try:
        yield
    finally:
        for cls, n, f in saved:
            setattr(cls, n, f)


def section1():
    print('1. canonical limit')
    mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    d = DLPNO_MP2(mf, auxbasis='cc-pvdz-ri', verbose=0, **FULL)
    d.kernel()
    ref = canonical_rmp2(mf, 'cc-pvdz-ri')
    report('water RHF: DLPNO-MP2 (all thresholds off) = DF-RMP2',
           abs(d.e_corr - ref) < 1e-8, f'{d.e_corr - ref:+.1e}')
    report('water RHF: e_tot = E_RHF + corr',
           abs(d.e_tot - mf.e_tot - d.e_corr) < 1e-12)

    mol = gto.M(atom=CH3, basis='cc-pvdz', spin=1, verbose=0)
    mf = scf.ROHF(mol).density_fit(auxbasis='cc-pvdz-jkfit').run(
        conv_tol=1e-11)
    d = DLPNO_MP2(mf, auxbasis='cc-pvdz-ri', verbose=0, **FULL)
    d.kernel()
    e2, e1 = canonical_romp2(mf, d.solver.ncore, 'cc-pvdz-ri', check_cc=True)
    report('CH3 ROHF: doubles = semicanonical UMP2 doubles',
           abs(d.e['lmp2'] - e2) < 1e-8, f'{d.e["lmp2"] - e2:+.1e}')
    report('CH3 ROHF: singles = semicanonical sum t1 f',
           abs(d.e['singles'] - e1) < 1e-10,
           f'{d.e["singles"]:.3e} vs {e1:.3e}')
    report('CH3 ROHF: e_tot = E_ROHF + lmp2 + singles',
           abs(d.e_tot - (mf.e_tot + e2 + e1)) < 1e-8,
           f'{d.e_tot - (mf.e_tot + e2 + e1):+.1e}')

    mfu = scf.UHF(mol).density_fit(auxbasis='cc-pvdz-jkfit').run(
        conv_tol=1e-11)
    d = DLPNO_MP2(mfu, auxbasis='cc-pvdz-ri', verbose=0, **FULL)
    d.kernel()
    report('CH3 UHF -> QRO: runs, reference energy above the UHF',
           d.solver.e_ref >= mfu.e_tot - 1e-10 and d.e['singles'] < 0,
           f'E(QRO) - E(UHF) {d.solver.e_ref - mfu.e_tot:.2e}, singles '
           f'{d.e["singles"]:.2e}')


def section2():
    print('2. call path')
    for label, atom, spin, ref in (('water RHF', WATER, 0, scf.RHF),
                                   ('CH3 ROHF', CH3, 1, scf.ROHF)):
        mol = gto.M(atom=atom, basis='cc-pvdz', spin=spin, verbose=0)
        mf = ref(mol).run(conv_tol=1e-11)
        try:
            with no_cc():
                DLPNO_MP2(mf, auxbasis='cc-pvdz-ri', verbose=0).kernel()
            ok, msg = True, 'no CC/triples stage reached'
        except AssertionError as exc:
            ok, msg = False, str(exc)
        report(f'{label}: DLPNO-MP2 never enters CCSD/triples', ok, msg)


def section3():
    print('3. corrections')
    mol = gto.M(atom=WATER + '; O 9 0 0.1173; H 9 0.7572 -0.4692; '
                'H 9 -0.7572 -0.4692', basis='cc-pvdz', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    d = DLPNO_MP2(mf, pno='normal', auxbasis='cc-pvdz-ri', verbose=0)
    d.kernel()
    e = d.e
    parts = e['lmp2_iter'] + e['sc_lmp2'] + e['dipole'] + e['pno_trunc']
    report('water dimer 9 A: corr = iter + eliminated + dipole + PNO',
           abs(parts - e['corr']) < 1e-12,
           f'iter {e["lmp2_iter"]:.8f} elim {e["sc_lmp2"]:.2e} dipole '
           f'{e["dipole"]:.2e} PNO {e["pno_trunc"]:.2e}')
    ref = canonical_rmp2(mf, 'cc-pvdz-ri')
    report('water dimer 9 A: dipole term nonzero, error vs canonical',
           e['dipole'] < 0 and abs(e['corr'] - ref) < 2e-5,
           f'{e["corr"] - ref:+.2e}')


def section4():
    print('4. thresholds vs canonical DF-MP2')
    from gpu4pyscf import scf as gscf
    mol = gto.M(atom=MOLS + 'alanine_dipeptide.xyz', basis='def2-svp',
                verbose=0)
    mf = gscf.RHF(mol).density_fit().run(conv_tol=1e-11)
    t = time.perf_counter()
    ref = canonical_rmp2(mf.to_cpu(), 'def2-svp-ri')
    tc = time.perf_counter() - t
    errs = []
    for pno in ('loose', 'normal', 'tight'):
        t = time.perf_counter()
        d = DLPNO_MP2(mf, pno=pno, auxbasis='def2-svp-ri', verbose=0)
        d.kernel()
        dt = time.perf_counter() - t
        errs.append(d.e_corr - ref)
        report(f'alanine dipeptide {pno}: error vs DF-RMP2',
               True, f'{errs[-1]:+.2e} Eh ({100 * d.e_corr / ref:.4f} %), '
               f'{dt:.1f} s (canonical CPU {tc:.1f} s)')
    report('alanine dipeptide: |error| decreases Loose > Normal > Tight, '
           'Tight > 99.9 %', abs(errs[0]) > abs(errs[1]) > abs(errs[2])
           and abs(errs[2] / ref) < 1e-3)

    mol = gto.M(atom=MOLS + 'tmc_ni_dithiolene.xyz', charge=-1, spin=1,
                basis='def2-svp', verbose=0)
    mf = gscf.ROHF(mol).density_fit()
    mf.level_shift = .2
    mf.max_cycle = 200
    mf.run(conv_tol=1e-10)
    # The shifted determinant is only a guess. A small DIIS space can
    # cycle at the unshifted Ni solution even after the energy plateaus.
    mf.level_shift = 0
    mf.diis_space = 14
    mf.run(mf.make_rdm1(), conv_tol=1e-11, conv_tol_grad=1e-7)
    residual = np.linalg.norm(mf.get_grad(
        mf.mo_coeff, mf.mo_occ, mf.get_fock(dm=mf.make_rdm1())).get())
    ok = mf.converged and residual < 1e-6
    report('Ni dithiolene ROHF converged', ok, f'{mf.e_tot:.10f}, |g|={residual:.2e}')
    if not ok:
        return
    errs = []
    ref = None
    for pno in ('loose', 'normal', 'tight'):
        t = time.perf_counter()
        d = DLPNO_MP2(mf, pno=pno, auxbasis='def2-svp-ri', verbose=0)
        d.kernel()
        dt = time.perf_counter() - t
        if ref is None:
            t = time.perf_counter()
            e2, e1 = canonical_romp2(mf.to_cpu(), d.solver.ncore,
                                     'def2-svp-ri')
            tc = time.perf_counter() - t
            ref = e2 + e1
            report('Ni dithiolene: singles = canonical', abs(
                d.e['singles'] - e1) < 1e-9, f'{d.e["singles"]:.6e}')
        errs.append(d.e_corr - ref)
        report(f'Ni dithiolene {pno}: error vs semicanonical ROMP2',
               True, f'{errs[-1]:+.2e} Eh ({100 * d.e_corr / ref:.4f} %), '
               f'{dt:.1f} s (canonical CPU {tc:.1f} s)')
    report('Ni dithiolene: |error| decreases, Tight > 99.9 %',
           abs(errs[0]) > abs(errs[1]) > abs(errs[2])
           and abs(errs[2] / ref) < 1e-3)


def section5():
    print('5. RHF gradient')
    mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0)

    def energy(m):
        mf = scf.RHF(m).run(conv_tol=1e-12)
        return DLPNO_MP2(mf, auxbasis='cc-pvdz-ri', verbose=0,
                         **FULL).kernel()
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    d = DLPNO_MP2(mf, auxbasis='cc-pvdz-ri', verbose=0, **FULL)
    d.kernel()
    t = time.perf_counter()
    g = d.nuc_grad_method().kernel()
    dt = time.perf_counter() - t
    xyz = mol.atom_coords()
    for h in (1e-3, 5e-4):
        err = 0.
        for ia, x in ((0, 2), (1, 1), (1, 2)):
            ep = xyz.copy()
            ep[ia, x] += h
            em = xyz.copy()
            em[ia, x] -= h
            fd = (energy(mol.set_geom_(ep, unit='Bohr', inplace=False))
                  - energy(mol.set_geom_(em, unit='Bohr', inplace=False))) \
                / (2 * h)
            err = max(err, abs(fd - g[ia, x]))
        report(f'water: analytic vs central difference, h = {h}',
               err < 2e-6, f'{err:.1e} Eh/bohr ({dt:.1f} s analytic)')


if __name__ == '__main__':
    for s in (section1, section2, section3, section4, section5):
        s()
    print('FAILED: ' + ', '.join(fails) if fails else 'all passed')
    sys.exit(1 if fails else 0)
