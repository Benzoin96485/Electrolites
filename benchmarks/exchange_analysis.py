"""Compare the decomposition of J and three-center determinants with ORCA 7, and
Heisenberg levels from broken-symmetry energies with full CI."""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from pyscf import gto
from pyscf.data.nist import HARTREE2WAVENUMBER

from electrolites.exchange import multicenter_exchange
from electrolites.exchange_analysis import (decompose, generalized_projection,
                                            magnetic_orbitals, recompose, site_hyperfine,
                                            spin_levels)

DATA = json.loads((Path(__file__).parent/'data/exchange_analysis_orca7.json').read_text())
CENTERS = {'hhe': ([[0], [2]], [.5, .5]), 'hfh': ([[0], [2]], [.5, .5]),
           'nhh': ([[0, 1], [2]], [1, .5])}


def _molecule(text):
    head, *xyz = text.split('* xyz ')[1].split('*')[0].strip().splitlines()
    charge, mult = map(int, head.split())
    return gto.M(atom=';'.join(xyz), charge=charge, spin=mult-1, basis='def2-svp', verbose=0)


def _mean_field(mol, method, gpu):
    if gpu:
        from gpu4pyscf import dft, scf
    else:
        from pyscf import dft, scf
    if method in ('uhf', 'rohf'):
        mf = getattr(scf, method.upper())(mol)
    else:
        mf = dft.UKS(mol, xc={'b3lyp': 'b3lypg'}.get(method, method))
        mf.grids.level = 5
    mf.conv_tol_grad = 1e-8
    return mf.run(conv_tol=1e-13)


def decomposition(name, gpu=False):
    """Energies minus ORCA (Eh) and J (cm^-1) of one two-center system."""
    ref = DATA['decomposition'][name]
    system, method = name.split('_')
    mf = _mean_field(_molecule(ref['input']), method, gpu)
    d = decompose(mf, *CENTERS[system], conv_tol=1e-12, conv_tol_grad=1e-8)
    e = d.energies
    mine = dict(hs_reference=e['nopt'][0], hs_magnetic=e['magnetic'][0], bs_nopt=e['nopt'][1],
                bs_core=e['core'][1], bs_magnetic=e['magnetic'][1])
    return dict(system=name, errors={k: float(v-ref['energies'][k]) for k, v in mine.items()},
                J_cm={k: float(v) for k, v in d.yamaguchi.items()}, printed=ref['printed_J_cm'],
                aufbau=d.aufbau, weights=d.weights.tolist())


def frozen_core_scan(level=3, ngrid=7):
    """PBE [H-F-H]−. Optimize the two spin orbitals with the core fixed.

    Start from natural orbitals of the high-spin density, independently
    of the QRO localization and constrained SCF of decompose(). Energies
    are in Eh. A second SCF releases the frozen core from this minimum.
    """
    from itertools import product
    from pyscf import dft
    from scipy.linalg import eigh
    from scipy.optimize import minimize
    ref = DATA['decomposition']['hfh_pbe']
    mol = _molecule(ref['input'])
    mf = dft.UKS(mol, xc='pbe')
    mf.grids.level = level
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)
    model = decompose(mf, *CENTERS['hfh'], conv_tol=1e-12, conv_tol_grad=1e-8)
    s = mf.get_ovlp()
    occ, natural = eigh(s @ mf.make_rdm1().sum(axis=0) @ s, s)
    na, nb = mol.nelec
    core = natural[:, -nb:]
    pair = natural[:, -na:-nb]
    assert np.allclose(occ[-na:-nb], 1., rtol=0, atol=1e-8)
    p = core @ core.T
    mol = mol.copy()
    mol.spin = 0
    bs = dft.UKS(mol, xc='pbe')
    bs.grids.level = level
    h = bs.get_hcore()

    def density(x):
        phi = np.column_stack([np.cos(x), np.sin(x)]) @ pair.T
        return p[None] + phi[:, :, None] * phi[:, None, :]

    def energy(x):
        dm = density(x)
        v = bs.get_veff(mol, dm)
        return float(bs.energy_tot(dm, h, v))

    points = np.linspace(0., np.pi, ngrid, endpoint=False)
    start = min(product(points, repeat=2), key=energy)
    best = minimize(energy, start, method='BFGS', tol=1e-6)
    bs.conv_tol, bs.conv_tol_grad = 1e-12, 1e-8
    bs.kernel(dm0=density(best.x))
    if not bs.converged or np.linalg.norm(best.jac) > 2e-5:
        raise RuntimeError('the independent angle search or the relaxed SCF failed')
    return dict(level=level, constrained=model.energies['core'][1], scan=float(best.fun),
                relaxed=float(bs.e_tot), orca_constrained=ref['energies']['bs_core'],
                orca_relaxed=ref['energies']['bs_relaxed'])


def network(gpu=False):
    """N and two H atoms: errors of all four determinants, and the spin levels."""
    ref = DATA['network']
    text = ref['input']
    states = ref['states']
    mf = _mean_field(_molecule(text), 'uhf', gpu)
    calc = multicenter_exchange(mf, [[0], [1], [2]], [1.5, .5, .5], keep_states=True,
                                signs=[s['signs'] for s in states], conv_tol=1e-13)
    from electrolites import efg_hfc
    out = dict(energy=max(abs(calc.fit.energies-[s['energy'] for s in states])),
               spin_square=max(abs(calc.spin_square-[s['spin_square'] for s in states])),
               contact=0., dipolar=0.)
    for state, s in zip(calc.states, states):
        for h in efg_hfc.hfc(state, verbose=0):
            x = s['hyperfine'][str(h['atom'])]
            out['contact'] = max(out['contact'], abs(h['A_iso']-x['contact']))
            out['dipolar'] = max(out['dipolar'], abs(h['principal_dip']-x['dipolar']).max())
    uco = [magnetic_orbitals(x, calc.centers) for x in calc.states]
    levels = spin_levels(calc.fit)
    a, residual = site_hyperfine(calc, [0, 1, 2])
    return dict(errors={k: float(v) for k, v in out.items()}, J_cm=calc.fit.couplings.tolist(),
                residual=float(abs(calc.fit.residuals).max()),
                overlaps=[u.sigma.tolist() for u in uco],
                orca_overlaps=[s['uco_overlap'] for s in states],
                pair_square=[u.pair_square.tolist() for u in uco], S=levels.S.tolist(),
                levels_cm=levels.energies.tolist(), projection=levels.projection.tolist(),
                site_A_iso=(np.trace(a, axis1=2, axis2=3)/3).tolist(), site_residual=residual)


def effective_couplings(mf, orbitals, pairs):
    """J of the des Cloizeaux Hamiltonian of a CASCI in the magnetic orbitals."""
    from pyscf import ao2mo, fci, scf
    mol, n = mf.mol, orbitals.shape[1]
    core = mf.mo_coeff[:, mf.mo_occ == 2]
    dm = 2*core @ core.T
    vj, vk = scf.hf.get_jk(mol, dm)
    h1 = orbitals.T @ (mf.get_hcore()+vj-.5*vk) @ orbitals
    h2 = ao2mo.restore(1, ao2mo.kernel(mol, orbitals), n)
    nelec = (n+1)//2, n//2
    addr, h = fci.direct_spin1.pspace(h1, h2, n, nelec, np=10**4)
    nb = fci.cistring.num_strings(n, nelec[1])
    up = [int(fci.cistring.addr2str(n, nelec[0], a//nb)) for a in addr]
    down = [int(fci.cistring.addr2str(n, nelec[1], a % nb)) for a in addr]
    neutral = [k for k in range(len(addr)) if not up[k] & down[k]]
    e, v = np.linalg.eigh(h)
    weight = (v[neutral]**2).sum(axis=0)
    pick = np.argsort(-weight)[:len(neutral)]
    p = v[neutral][:, pick]
    s, u = np.linalg.eigh(p.T @ p)
    q = p @ (u/np.sqrt(s)) @ u.T
    heff = q @ np.diag(e[pick]) @ q.T
    out = []
    for i, j in pairs:
        # A spin exchange of i and j couples two neutral determinants by -J_ij.
        x = [heff[a, b]*np.sign(h[neutral[a], neutral[b]]) for a, b in
             combinations(range(len(neutral)), 2)
             if up[neutral[a]] ^ up[neutral[b]] == (1 << i | 1 << j)]
        out.append(np.mean(x)*HARTREE2WAVENUMBER)
    return np.array(out)


CLUSTERS = {
    'H3 2.4': ('H 0 0 0; H 0 0 2.4; H 2.35 0 1.1', [[0], [1], [2]]),
    'H3 3.0': ('H 0 0 0; H 0 0 3; H 2.9 0 1.3', [[0], [1], [2]]),
    'H4': ('H 0 0 0; H 0 0 2.6; H 2.5 0 0; H 2.7 0 2.5', [[0], [1], [2], [3]]),
    'H-He-H-He-H': ('H 0 0 0; He 0 0 1.6; H 0 0 3.2; He 0 0 4.75; H 0 0 6.3', [[0], [2], [4]])}


def definitions(name):
    """Kinetic exchange of both decompositions and of the CI, and relaxed couplings."""
    from pyscf import scf
    atoms, centers = CLUSTERS[name]
    n = len(centers)
    mol = gto.M(atom=atoms, spin=n, basis='6-31g', verbose=0)
    ro, hf = (x(mol) for x in (scf.ROHF, scf.UHF))
    for mf in (ro, hf):
        mf.conv_tol_grad = 1e-8
        mf.run(conv_tol=1e-13)
    r, d = recompose(ro, centers), decompose(ro, centers, [.5]*n)
    calc = multicenter_exchange(hf, centers, [.5]*n, conv_tol=1e-12)
    gp = generalized_projection(calc)
    return dict(system=name, pairs=r.pairs, direct=r.direct.tolist(),
                kinetic_ci=(effective_couplings(ro, r.orbitals, r.pairs)-r.direct).tolist(),
                kinetic_recompose=r.kinetic.tolist(), kinetic_network=d.kinetic.tolist(),
                polarization=r.polarization.tolist(), J_nominal=calc.fit.couplings.tolist(),
                J_projected=gp.couplings.tolist(), antiparallel=gp.antiparallel.tolist())


def fci_levels(atoms, basis='6-31g'):
    """Heisenberg levels and spin populations of hydrogen clusters against full CI."""
    from pyscf import ao2mo, fci, scf
    n = len(atoms)
    mol = gto.M(atom=[('H', x) for x in atoms], spin=n, basis=basis, verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-12)
    calc = multicenter_exchange(mf, [[i] for i in range(n)], [.5]*n, keep_states=True,
                                conv_tol=1e-12)
    levels, projected = spin_levels(calc.fit), spin_levels(generalized_projection(calc))
    ro = scf.ROHF(mol).run(conv_tol=1e-12)
    c = ro.mo_coeff
    h, eri = c.T @ ro.get_hcore() @ c, ao2mo.kernel(mol, c)
    e, s = mol.intor('int1e_ovlp'), None
    w, u = np.linalg.eigh(e)
    root = (u*np.sqrt(w)) @ u.T
    exact = []
    for twice in range(n, -1, -2):
        nelec = (n+twice)//2, (n-twice)//2
        solver = fci.direct_spin1.FCI()
        solver.conv_tol, solver.max_cycle = 1e-12, 300
        s = .5*twice
        solver = fci.addons.fix_spin_(solver, shift=.5, ss=s*(s+1))
        k = int((levels.count*(levels.S == s)).sum())
        ev, ci = solver.kernel(h, eri, h.shape[0], nelec, nroots=k, ecore=mol.energy_nuc())
        for x, v in zip(np.atleast_1d(ev), ci if k > 1 else [ci]):
            da, db = solver.make_rdm1s(v, h.shape[0], nelec)
            p = ((root @ c @ (da-db)) * (root @ c)).sum(axis=1)
            pop = [p[a:b].sum()/2 for _, _, a, b in mol.aoslice_by_atom()]
            exact.append((float(x), s, float(solver.spin_square(v, h.shape[0], nelec)[0]),
                          [float(q/s) if s else 0. for q in pop]))
    exact.sort()
    return dict(levels=[dict(S=float(a), E=float(b), c=p.tolist()) for a, b, p in
                        zip(levels.S, levels.total, levels.projection)],
                projected=[dict(S=float(a), E=float(b), c=p.tolist()) for a, b, p in
                           zip(projected.S, projected.total, projected.projection)],
                fci=[dict(S=x[1], ss=x[2], E=x[0], c=x[3]) for x in exact],
                J_cm=calc.fit.couplings.tolist())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--scan', type=int, help='only run the CPU PBE angle scan at this grid level')
    args = parser.parse_args()
    if args.scan is not None:
        print(json.dumps(frozen_core_scan(level=args.scan)))
        raise SystemExit
    for name in DATA['decomposition']:
        print(name, json.dumps(decomposition(name, args.gpu)), flush=True)
    print('network', json.dumps(network(args.gpu)), flush=True)
    if not args.gpu:
        for name in CLUSTERS:
            print('definitions', json.dumps(definitions(name)), flush=True)
        for atoms in ([(0, 0, 0), (0, 0, 2.4), (2.35, 0, 1.1)],
                      [(0, 0, 0), (0, 0, 3.), (2.9, 0, 1.3)],
                      [(0, 0, 0), (0, 0, 2.2), (2.3, 0, 0), (2.5, 0, 2.4)]):
            print('fci', json.dumps(fci_levels(atoms)), flush=True)
