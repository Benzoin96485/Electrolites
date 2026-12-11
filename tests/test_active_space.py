"""UNO, UCO, QRO, AVAS and orbital tracking on the GPU
(``electrolites.active_space``; roadmap M1 first-queue item 3):

1. UNO occupations against PySCF's ``mcscf.addons.make_natural_orbitals``
   (1e-10), orthonormality, trace = N; the UNO active space of FeCl4-
   (S=5/2) holds its five unpaired electrons;
2. UCO: ``<S^2>`` from the corresponding-orbital overlaps equals
   ``mf.spin_square()`` (1e-10), and the overlaps against ORCA 6.1.1
   (``! UHF UCO``, VeryTightSCF; printed with 5 decimals);
3. QRO against the host implementation the open-shell DLPNO uses
   (``dlpno.ref_uhf.qro``): orbital energies, spans of the three blocks,
   and each block canonical for the spin-averaged Fock matrix;
4. AVAS against PySCF's ``mcscf.avas`` (``openshell_option=3``) on RHF
   ferrocene (Fe 3d) and ROHF FeCl4- (Fe 3d): same CAS and the same active
   span; on the UHF of FeCl4- (QRO orbitals) the same CAS as on the ROHF;
   boundary weights and SOMO weights reported;
5. tracking: a result against itself gives cosines of 1; FeCl4- with the
   Fe-Cl bonds stretched by 3 % keeps the Fe 3d CAS (same size, smallest
   active cosine > 0.98); ``match_orbitals`` undoes a random signed
   permutation; the Cu macrocycle (60 atoms, S=3/2) as the larger case.

    python tests/test_active_space.py
"""
import os
import sys
import time

import numpy as np
import cupy as cp

import electrolites
electrolites.enable('active_space')

from pyscf import gto, mcscf                                   # noqa: E402
from pyscf.mcscf import avas as cpu_avas                       # noqa: E402
from gpu4pyscf import scf                                      # noqa: E402
from electrolites import active_space as AS                    # noqa: E402

MOLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..',
                    'benchmarks', 'molecules', '')
fails = []


def report(label, ok, detail=''):
    if not ok:
        fails.append(label)
    print(f'  {"ok  " if ok else "FAIL"} {label:60s} {detail}', flush=True)


def fecl4(scale=1.0):
    mol = gto.M(atom=MOLS + 'tmc_fecl4.xyz', charge=-1, spin=5,
                basis='def2-svp', verbose=0)
    if scale != 1.0:
        xyz = mol.atom_coords()
        xyz = xyz[0] + (xyz - xyz[0]) * scale
        mol = mol.set_geom_(xyz, unit='Bohr', inplace=False)
    return mol


def converge(mf, tight=False, dm0=None):
    mf.conv_tol = 1e-12 if tight else 1e-10
    mf.max_cycle = 200
    if tight:
        mf.conv_tol_grad = 3e-7
        mf.direct_scf = False   # incremental J/K rounding floors |g|
    mf.kernel(dm0=dm0)
    if not mf.converged:
        # DIIS can stall on the open-shell TM cases at the tight gradient
        # target: settle with a level shift, then finish unshifted
        mf.level_shift = .25
        mf.kernel(dm0=mf.make_rdm1())
        mf.level_shift = 0
        mf.kernel(dm0=mf.make_rdm1())
    assert mf.converged
    return mf


# ORCA 6.1.1 UCO overlaps printed below 1.00000 (5 decimals; UHF/def2-SVP
# NoRI VeryTightSCF, same geometries).  CuCl2 also prints a 0.00000 for the
# unpaired alpha orbital, left out here (sigma holds the N_beta pairs).
ORCA_UCO = {
    'FeCl4-': [0.99999, 0.99999, 0.99999, 0.99998, 0.99998, 0.99998, 0.99994,
               0.99993, 0.99993, 0.99985, 0.99942, 0.9994, 0.9985, 0.99846,
               0.99829],
    'CuCl2': [0.99999, 0.99999, 0.99999, 0.99997, 0.99996, 0.99996, 0.99996,
              0.99996, 0.99994, 0.99994, 0.99978, 0.99779],
}


def test_uno_uco_qro(label, mf, orca=None):
    mol = mf.mol
    t = time.perf_counter()
    u = AS.uno(mf)
    tu = time.perf_counter() - t
    noon, _ = mcscf.addons.make_natural_orbitals(mf.to_cpu())
    s = mf.get_ovlp()
    orth = float(abs(u['mo'].T @ s @ u['mo'] - cp.eye(mol.nao)).max())
    err = float(abs(np.sort(u['occ']) - np.sort(noon)).max())
    report(f'{label}: UNO occupations vs PySCF, orthonormal',
           err < 1e-10 and orth < 1e-10, f'{err:.1e} {orth:.1e} ({tu:.2f} s)')
    report(f'{label}: UNO trace and active space',
           abs(u['occ'].sum() - mol.nelectron) < 1e-9
           and u['ncas'] >= mol.spin and u['nelecas'] >= mol.spin,
           f'CAS({u["nelecas"]},{u["ncas"]}) core {u["ncore"]}')

    c = AS.uco(mf)
    ss, _ = mf.spin_square()
    report(f'{label}: UCO <S^2> = spin_square', abs(c['s2'] - float(ss)) < 1e-10,
           f'{c["s2"]:.8f} vs {float(ss):.8f}; {c["n_polarised"]} pairs '
           f'< 0.99, min sigma {c["sigma"].min():.5f}')
    if orca is not None:
        sig = np.sort(c['sigma'])[:len(orca)]
        err = float(abs(sig - np.sort(orca)).max())
        report(f'{label}: UCO overlaps vs ORCA ({len(orca)} below 1.00000)',
               err < 1e-5 and len(c['sigma']) == mol.nelec[1],
               f'{err:.1e}; lowest {sig[0]:.6f} vs {min(orca)}')

    from electrolites.dlpno.ref_uhf import qro as host_qro
    q = AS.qro(mf)
    ch, nd, ns = host_qro(mf)
    blocks = (slice(0, nd), slice(nd, nd + ns), slice(nd + ns, mol.nao))
    cosmin = min(AS.subspace_overlap(q['mo'][:, b], ch[:, b], s).min()
                 for b in blocks if b.stop > b.start)
    dm = mf.make_rdm1()
    f = mf.get_fock(dm=dm)
    fav = .5 * (f[0] + f[1])
    fmo = q['mo'].T @ fav @ q['mo']
    offd = max(float(abs(fmo[b, b] - cp.diag(cp.diag(fmo[b, b]))).max())
               for b in blocks if b.stop > b.start)
    eh = np.concatenate([np.linalg.eigvalsh(ch[:, b].T @ fav.get() @ ch[:, b])
                         for b in blocks if b.stop > b.start])
    err = float(abs(q['mo_energy'] - eh).max())
    report(f'{label}: QRO vs host (energies, block spans, canonical)',
           err < 1e-9 and 1 - cosmin < 1e-9 and offd < 1e-9,
           f'{err:.1e} {1 - cosmin:.1e} {offd:.1e}')


def pyscf_avas(mf, labels, threshold):
    a = cpu_avas.AVAS(mf.to_cpu(), labels, threshold=threshold,
                      openshell_option=3, minao='minao', verbose=0)
    ncas, nelecas, mo = a.kernel()
    return ncas, nelecas, mo, a.ncore if hasattr(a, 'ncore') else None


def test_avas(label, mf, labels, threshold=0.2):
    mol = mf.mol
    t = time.perf_counter()
    r = AS.avas(mf, labels, threshold=threshold, verbose=0)
    dt = time.perf_counter() - t
    ncas, nelecas, mo, _ = pyscf_avas(mf, labels, threshold)
    ncore = (mol.nelectron - nelecas) // 2
    s = mf.get_ovlp()
    act = AS.subspace_overlap(r['mo'][:, r['ncore']:r['ncore'] + r['ncas']],
                              mo[:, ncore:ncore + ncas], s)
    report(f'{label}: AVAS {labels} vs PySCF openshell_option=3',
           (r['ncas'], r['nelecas']) == (ncas, nelecas)
           and 1 - act.min() < 1e-8,
           f'CAS({r["nelecas"]},{r["ncas"]}) vs CAS({nelecas},{ncas}); '
           f'1-cos {1 - act.min():.1e} ({dt:.2f} s)')
    report(f'{label}: AVAS boundary weights straddle the threshold',
           all(w is None or (w >= threshold if i == 0 else w < threshold)
               for blk in r['boundary'].values() for i, w in enumerate(blk)),
           f'occ {r["boundary"]["occ"]} vir {r["boundary"]["vir"]}')
    return r


if __name__ == '__main__':
    print('1-3. UNO, UCO, QRO')
    mf_fe = converge(scf.UHF(fecl4()), tight=True)
    mol_cu = gto.M(atom=MOLS + 'tmc_cucl2.xyz', spin=1, basis='def2-svp',
                   verbose=0)
    mf_cu = converge(scf.UHF(mol_cu), tight=True)
    test_uno_uco_qro('FeCl4-/UHF', mf_fe, ORCA_UCO.get('FeCl4-'))
    test_uno_uco_qro('CuCl2/UHF', mf_cu, ORCA_UCO.get('CuCl2'))

    print('4. AVAS')
    fc = gto.M(atom=MOLS + 'tmc_ferrocene.xyz', basis='def2-svp', verbose=0)
    test_avas('ferrocene/RHF', converge(scf.RHF(fc)), ['Fe 3d'])
    mf_ro = converge(scf.ROHF(fecl4()), dm0=mf_fe.make_rdm1())
    r_ro = test_avas('FeCl4-/ROHF', mf_ro, ['Fe 3d'])
    r_u = AS.avas(mf_fe, ['Fe 3d'], threshold=0.2, verbose=0)
    cos = AS.subspace_overlap(
        r_u['mo'][:, r_u['ncore']:r_u['ncore'] + r_u['ncas']],
        r_ro['mo'][:, r_ro['ncore']:r_ro['ncore'] + r_ro['ncas']],
        mf_fe.get_ovlp())
    report('FeCl4-/UHF (QRO) AVAS: same CAS as ROHF, overlapping span',
           (r_u['ncas'], r_u['nelecas']) == (r_ro['ncas'], r_ro['nelecas'])
           and cos.min() > 0.95 and r_u['reference'] == 'qro'
           and len(r_u['w_somo']) == 5,
           f'CAS({r_u["nelecas"]},{r_u["ncas"]}), min cos {cos.min():.4f}, '
           f'SOMO weights {np.round(r_u["w_somo"], 3)}')

    print('5. tracking')
    t = AS.track(r_u, r_u, mf_fe.mol)
    report('track: a result against itself',
           all(abs(t[k] - 1).max() < 1e-9 for k in ('core', 'active',
                                                     'virtual'))
           and (t['active_perm'] == np.arange(r_u['ncas'])).all(),
           f'max 1-cos {max(abs(t[k] - 1).max() for k in ("core", "active", "virtual")):.1e}')
    mol2 = fecl4(1.03)
    mf2 = converge(scf.UHF(mol2), tight=True)
    r2 = AS.avas(mf2, ['Fe 3d'], n_occ=r_u['n_occ'], n_vir=r_u['n_vir'],
                 verbose=0)
    t = AS.track(r_u, r2, mf_fe.mol, mol2)
    report('track: FeCl4- with Fe-Cl stretched 3 %',
           t['same_size'] and t['min_active'] > 0.98
           and min(abs(t['active_overlap'])) > 0.9,
           f'min active cos {t["min_active"]:.5f}, min matched |<i|j>| '
           f'{min(abs(t["active_overlap"])):.4f}')
    rng = np.random.default_rng(7)
    act = r_u['mo'][:, r_u['ncore']:r_u['ncore'] + r_u['ncas']]
    perm = rng.permutation(r_u['ncas'])
    sign = cp.asarray(rng.choice([-1., 1.], r_u['ncas']))
    p, ov = AS.match_orbitals(act, act[:, perm] * sign, mf_fe.get_ovlp())
    report('match_orbitals undoes a signed permutation',
           (perm[p] == np.arange(r_u['ncas'])).all()
           and np.allclose(abs(ov), 1, atol=1e-9),
           f'{perm} -> {p}')

    print('larger case: Cu macrocycle (60 atoms, S=3/2)')
    mol = gto.M(atom=MOLS + 'tmc_cu_macrocycle.xyz', charge=2, spin=3,
                basis='def2-svp', verbose=0)
    mf = converge(scf.UHF(mol).density_fit())
    t0 = time.perf_counter()
    u = AS.uno(mf)
    c = AS.uco(mf)
    q = AS.qro(mf)
    r = AS.avas(mf, ['Cu 3d'], threshold=0.2, verbose=0)
    dt = time.perf_counter() - t0
    ss, _ = mf.spin_square()
    report('Cu macrocycle: UNO/UCO/QRO/AVAS', abs(c['s2'] - float(ss)) < 1e-9
           and abs(u['occ'].sum() - mol.nelectron) < 1e-8
           and r['ncas'] >= 3, f'CAS({r["nelecas"]},{r["ncas"]}) UNO '
           f'CAS({u["nelecas"]},{u["ncas"]}), nao {mol.nao}, {dt:.2f} s')
    print('FAILED: ' + ', '.join(fails) if fails else 'all passed')
    sys.exit(1 if fails else 0)
