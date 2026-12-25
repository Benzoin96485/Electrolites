"""Compare SCF solvers on easy and hard determinants (docs/M1_TRAH_SCF.md).

    python benchmarks/trah_scf.py small            # CPU PySCF
    python benchmarks/trah_scf.py small complex --gpu --json out.json
    python benchmarks/trah_scf.py orca             # stored ORCA 7 energies

Every solver starts from the same initial guess. The last column follows each
converged result with TRAH: a drop above 1e-7 Eh means that the solver had
stopped at a saddle point.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from pyscf import gto

from electrolites import trah
from electrolites._population import host

WATER = 'O 0 0 0; H 0 .8 .6; H .1 -.75 .62'
CUCL = '''Cu 0 0 1.7; Cu 0 0 -1.7; Cl 0 1.6 0; Cl 0 -1.6 0; Cl 1.55 0 3.2; Cl -1.55 0 3.2;
          Cl 1.55 0 -3.2; Cl -1.55 0 -3.2'''
FES = '''Fe 1.35 0 0; Fe -1.35 0 0; S 0 1.75 0; S 0 -1.75 0; S 2.70 0 1.88; S 2.70 0 -1.88;
         S -2.70 0 1.88; S -2.70 0 -1.88; H 3.55 .95 1.95; H 3.55 -.95 -1.95;
         H -3.55 .95 1.95; H -3.55 -.95 -1.95'''
# name: atoms, charge, spin, class, functional, solvent, density fitting, atoms with flipped spin
SMALL = {
    'H2O+ UKS/PBE0': (WATER, 1, 1, 'UKS', 'pbe0', False, False),
    'OH UKS/B3LYP': ('O 0 0 0; H 0 0 .97', 0, 1, 'UKS', 'b3lyp', False, False),
    'OH UKS/B3LYP C-PCM': ('O 0 0 0; H 0 0 .97', 0, 1, 'UKS', 'b3lyp', True, False),
    'N2 2.2 A UHF': ('N 0 0 0; N 0 0 2.2', 0, 0, 'UHF', None, False, False),
    'FeO quintet UHF': ('Fe 0 0 0; O 0 0 1.62', 0, 4, 'UHF', None, False, False),
    'FeO quintet ROHF': ('Fe 0 0 0; O 0 0 1.62', 0, 4, 'ROHF', None, False, False),
    'CoF2 quartet UKS/B3LYP': ('Co 0 0 0; F 0 0 1.75; F 0 0 -1.75', 0, 3, 'UKS', 'b3lyp', False, False),
    'Cr2 1.7 A UHF': ('Cr 0 0 0; Cr 0 0 1.7', 0, 0, 'UHF', None, False, False),
}
COMPLEX = {
    'Cu2Cl6(2-) triplet UKS/B3LYP': (CUCL, -2, 2, 'UKS', 'b3lyp', False, True),
    'Cu2Cl6(2-) AFM UKS/B3LYP': (CUCL, -2, 0, 'UKS', 'b3lyp', False, True, 2, [0]),
    'Fe2S2(SH)4(2-) high spin UKS/PBE': (FES, -2, 10, 'UKS', 'pbe', False, True),
    'Fe2S2(SH)4(2-) AFM UKS/PBE': (FES, -2, 0, 'UKS', 'pbe', False, True, 10, [0]),
    'Fe2S2(SH)4(2-) AFM UKS/B3LYP': (FES, -2, 0, 'UKS', 'b3lyp', False, True, 10, [0]),
}


def build(case, gpu, spin=None):
    atom, charge, s, kind, xc, solvent, fitted = case[:7]
    if gpu:
        from gpu4pyscf import dft, scf
    else:
        from pyscf import dft, scf
    mol = gto.M(atom=atom, charge=charge, spin=s if spin is None else spin, basis='def2-svp', verbose=0)
    mf = getattr(dft, kind)(mol, xc=xc) if xc else getattr(scf, kind)(mol)
    if fitted:
        mf = mf.density_fit()
    if solvent:
        mf = mf.PCM()
        mf.with_solvent.method, mf.with_solvent.eps = 'C-PCM', 78.4
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-9, 1e-6, 200
    return mf


def guess(case, gpu):
    """Common starting density. Antiferromagnetic cases exchange the spin
    blocks of the flipped atoms in the high-spin density."""
    mf = build(case, gpu)
    if len(case) == 7:
        return mf.get_init_guess()
    high = build(case, gpu, case[7])
    trah.kernel(high, check=False)
    d = np.array(host(high.make_rdm1()))
    at = np.zeros(high.mol.nao, bool)
    for i in case[8]:
        at[slice(*high.mol.aoslice_by_atom()[i, 2:])] = True
    pair = at[:, None] | at
    d[:, pair] = d[::-1][:, pair]
    if gpu:
        import cupy
        d = cupy.asarray(d)
    return d


def sync(gpu):
    if gpu:
        import cupy
        cupy.cuda.get_current_stream().synchronize()
    return time.perf_counter()


def run(name, case, solver, gpu, dm):
    mf = build(case, gpu)
    t = sync(gpu)
    row = dict(case=name, solver=solver)
    if solver in ('trah', 'auto'):
        r = trah.kernel(mf, dm0=dm, start=solver)
        row.update({k: r[k] for k in ('status', 'macro', 'rejected', 'fock_builds', 'products', 'saddles')},
                   cycles=r.get('diis_cycles', 0), eigenvalue=(r['eigenvalues'] or [None])[0])
    elif solver == 'ciah':
        so = mf.newton()
        so.max_cycle = 100
        f = mf.get_fock(dm=dm)
        extra = dict(x=mf.check_linear_dependency(mf.get_ovlp())) if gpu else {}
        e, c = mf.eig(f, mf.get_ovlp(), **extra)
        so.kernel(c, mf.get_occ(e, c))
        for k in ('mo_coeff', 'mo_occ', 'mo_energy', 'e_tot', 'converged'):
            setattr(mf, k, getattr(so, k))
    else:
        mf.kernel(dm0=dm)
        row['cycles'] = int(mf.cycles)
    row.update(seconds=sync(gpu)-t, energy=float(mf.e_tot), converged=bool(mf.converged),
               s2=float(mf.spin_square()[0]))
    follow = build(case, gpu)
    r = trah.kernel(follow, mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ)
    row.update(gradient=float(trah.gradient_hessian(mf)[1] @ trah.gradient_hessian(mf)[1])**.5,
               drop=row['energy']-r['e_tot'], follow_saddles=r['saddles'])
    print(f"{name:34s} {solver:9s} E {row['energy']:.8f} {str(row['converged']):5s} |g| {row['gradient']:.1e} "
          f"cycles {row.get('cycles', '-')} macro {row.get('macro', '-')} fock {row.get('fock_builds', '-')} "
          f"products {row.get('products', '-')} {row['seconds']:.1f} s  drop {row['drop']:.1e}", flush=True)
    return row


def complete(mf, index, orbitals):
    """All orbitals of one spin with the given ones in columns ``index``."""
    s, f = mf.get_ovlp(), np.array(orbitals)
    w, u = np.linalg.eigh(np.linalg.inv(s) - f @ f.T)
    x = u[:, len(index):]*np.sqrt(w[len(index):])
    w, u = np.linalg.eigh(x.T @ s @ x)
    x = x @ u / np.sqrt(w)
    x = x @ np.linalg.eigh(x.T @ mf.get_fock(dm=mf.get_init_guess())[0] @ x)[1]
    out = np.zeros((len(s), len(s)))
    out[:, index] = f
    out[:, [i for i in range(len(s)) if i not in index]] = x
    return out


def orca():
    """Energies minus ORCA 7 TRAH, runs from ORCA's orbitals and constraints."""
    from pyscf import scf
    data = json.loads((Path(__file__).parent / 'data' / 'trah_orca7.json').read_text())
    tight = dict(conv_tol=1e-10, conv_tol_grad=1e-6)
    for name, c in data['energies'].items():
        case = [dict(CUCL=CUCL, FES=FES).get(c['atom'], c['atom']), c['charge'], c['spin'], c['kind'], None, False, False]
        dm = guess(case + c.get('flip', []), False)
        for start in ('trah', 'auto'):
            mf = build(case, False)
            r = trah.kernel(mf, dm0=dm, start=start, **tight)
            print(f"{name:24s} {start:4s} E {r['e_tot']:.9f}  minus ORCA {r['e_tot']-c['energy']:+.1e}  "
                  f"<S2> {mf.spin_square()[0]:.4f} (ORCA {c['s2']:.4f})  lowest eigenvalue {r['eigenvalues'][0]:.1e}",
                  flush=True)
        if 'occupied' in c:
            mf = build(case, False)
            nocc = [len(o[0]) for o in c['occupied']]
            start = np.array([complete(mf, range(n), o) for n, o in zip(nocc, c['occupied'])])
            occ = np.array([[1.]*n + [0.]*(mf.mol.nao-n) for n in nocc])
            e, g = trah.gradient_hessian(mf, start, occ)[:2]
            r = trah.kernel(mf, mo_coeff=start, mo_occ=occ, **tight)
            print(f"{'  from ORCA orbitals':24s}      E {e:.9f}  minus ORCA {e-c['energy']:+.1e}  |g| "
                  f"{np.linalg.norm(g):.1e}  saddle points left {r['saddles']}, final E {r['e_tot']:.9f}", flush=True)
    mol = gto.M(atom=data['constraints']['atom'], basis='def2-svp', verbose=0)
    free = scf.UHF(mol).run()
    occ = np.zeros((2, mol.nao))
    occ[:, :5] = 1
    for name, c in data['constraints']['cases'].items():
        mf = scf.UHF(mol)
        start = np.array([complete(mf, i, o) for i, o in zip(c['frozen'], c['orbitals'])])
        r = trah.kernel(mf, mo_coeff=start, mo_occ=occ, frozen=c['frozen'], conv_tol=1e-11, conv_tol_grad=1e-7)
        print(f"{name:28s} E {r['e_tot']:.9f}  minus ORCA {r['e_tot']-c['energy']:+.1e}  "
              f"above the free minimum {r['e_tot']-free.e_tot:.6f}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('sets', nargs='+', choices=['small', 'complex', 'orca'])
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--json')
    a = p.parse_args()
    if 'orca' in a.sets:
        orca()
    cases = {k: v for s in a.sets if s != 'orca' for k, v in dict(small=SMALL, complex=COMPLEX)[s].items()}
    if not cases:
        return
    if a.gpu:                                            # compile kernels before timing
        warm = build(SMALL['H2O+ UKS/PBE0'], True)
        trah.kernel(warm)
        build(SMALL['H2O+ UKS/PBE0'], True).density_fit().kernel()
    starts = {k: guess(v, a.gpu) for k, v in cases.items()}
    rows = [run(k, v, s, a.gpu, starts[k]) for k, v in cases.items() for s in ('diis', 'ciah', 'trah', 'auto')]
    if a.gpu:
        import electrolites
        electrolites.patch('adaptive_scf')
        rows += [run(k, v, 'adaptive', True, starts[k]) for k, v in cases.items() if v[3] == 'UKS']
    if a.json:
        with open(a.json, 'w') as f:
            json.dump(dict(gpu=a.gpu, rows=rows), f, indent=1)


if __name__ == '__main__':
    main()
