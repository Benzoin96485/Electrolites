"""Independent, fully reconverged AO fields for fragment DLPNO densities."""
import argparse
from copy import copy
from itertools import combinations_with_replacement
import json
from pathlib import Path

import numpy as np
from pyscf import cc, gto, mp, scf

from benchmarks import dlpno_fragment_gradient as rhf
from benchmarks import dlpno_fragment_open as high_spin
from benchmarks import dlpno_fragment_ucc as ucc
from electrolites import dlpno_field


def problem(case, kind, level):
    if case == 'full':
        mol, opts = ucc.problem('full')
        if kind == 'rhf':
            atoms = ';'.join(rhf.TRIMER.split(';')[:3]).rsplit('H ', 1)
            mol = gto.M(atom='He '.join(atoms), basis='def2-svp', verbose=0)
        opts['frozen_core'] = False
    elif kind == 'rhf':
        if case == 'mixed':
            mol, opts = rhf.problem('trimer' if level == 'mp2' else 'ccsd')
        elif case == 'frozen':
            mol, opts = rhf.problem('ccsd_water' if level == 'ccsd' else 'water_h2')
        elif case in ('charged', 'all-hf'):
            mol = gto.M(atom='He .23 .02 -.35; H .1 .02 .7', charge=1,
                        basis='def2-svp', verbose=0)
            _, opts = ucc.problem('full')
            opts.update(fragments=[[0], [1]], frozen_core=False)
            if case == 'all-hf':
                if level != 'mp2':
                    raise ValueError('HF-only exclusions require RHF MP2')
                opts['pair_levels'] = {(0, 0): 'hf', (1, 1): 'hf', (0, 1): 'hf'}
        else:
            raise ValueError('Unknown RHF field geometry')
    else:
        names = dict(mixed='doublet', frozen='nh2', triplet='triplet')
        if level == 'ccsd':
            names['early'] = 'early'
        if case not in names:
            raise ValueError('Unknown open-shell field geometry')
        mol, opts = (ucc if level == 'ccsd' else high_spin).problem(names[case])
    if kind == 'qro':
        opts.update(qro_fock='spin_blocks')
    opts.update(E_CONVERGENCE=1.e-12, R_CONVERGENCE=1.e-11, MAXITER=220, T_CUT_ITER=0.)
    return mol, opts


def solver(parent):
    return getattr(parent, 'solver', parent)


def solve(mol, opts, *, kind, level, driver='cpu', potential=None, previous=None, singles=False,
          triples=None):
    """Rebuild the complete field Hamiltonian, SCF state and correlation problem."""
    mf = dict(rhf=scf.RHF, rohf=scf.ROHF, qro=scf.UHF)[kind](mol)
    if potential is not None:
        h = mf.get_hcore()
        v = np.asarray(potential)
        mf.get_hcore = lambda *args: h+v
        if kind == 'rohf' and v.ndim == 3:
            # PySCF ROHF accepts a common hcore in get_fock. Give each
            # spin its external matrix before the Roothaan projection.
            # The energy routine accepts the two hcore matrices directly.
            original = mf.get_fock

            def get_fock(h1e=None, s1e=None, vhf=None, dm=None, *args, **kwargs):
                if vhf is None:
                    vhf = mf.get_veff(mol, dm)
                return original(h, s1e, vhf+v, dm, *args, **kwargs)

            mf.get_fock = get_fock
    dm0 = None if previous is None else previous.mf.make_rdm1()
    mf.set(conv_tol=2.e-14, conv_tol_grad=1.e-10, max_cycle=240)
    mf.kernel(dm0=dm0)
    if kind == 'rhf':
        return rhf.from_scf(mf, opts, driver=driver, reference=previous, ccsd=level == 'ccsd',
                            triples=triples)
    return high_spin.from_scf(mf, opts, kind=kind, driver=driver, previous=previous,
                              singles=singles, ccsd=level == 'ccsd', triples=triples)


def canonical(parent, level, auxbasis, *, triples=False):
    """Independent DF-MP2 or DF-CCSD[(T)] in the full space, no frozen core."""
    s = solver(parent)
    mf = s.mf
    singles = 0.
    if mf.mol.spin:
        # Use the determinant chosen by the energy. Reconstruct spin
        # Fock matrices, diagonalize occupied and virtual blocks separately
        # and pass the resulting spin orbitals to canonical PySCF.
        c = s.C_ref
        uhf = scf.UHF(mf.mol)
        uhf.get_hcore = mf.get_hcore
        dm = np.array([c[:, :n] @ c[:, :n].T for n in mf.mol.nelec])
        uhf.e_tot = uhf.energy_tot(dm=dm)
        uhf.converged = True
        eps, coeff, occ = [], [], []
        for f, n in zip(uhf.get_fock(dm=dm), mf.mol.nelec, strict=True):
            a, b = c[:, :n], c[:, n:]
            ea, u = np.linalg.eigh(a.T @ f @ a)
            eb, v = np.linalg.eigh(b.T @ f @ b)
            a, b = a @ u, b @ v
            eps.append(np.concatenate((ea, eb)))
            coeff.append(np.hstack((a, b)))
            occ.append(np.arange(c.shape[1]) < n)
            if level == 'mp2' and 'singles' in parent.e:
                singles += np.sum((a.T @ f @ b)**2/(ea[:, None]-eb))
        mf = uhf
        mf.mo_coeff, mf.mo_energy = np.array(coeff), np.array(eps)
        mf.mo_occ = np.array(occ, dtype=float)
    else:
        mf = copy(mf)
    if triples and (level != 'ccsd' or s.orb.ncore):
        raise ValueError('The canonical triples control requires an all-electron CCSD parent')
    if level == 'mp2':
        engine = (mp.UMP2 if mf.mol.spin else mp.MP2)(mf).density_fit(auxbasis=auxbasis)
        engine.kernel()
    else:
        engine = (cc.UCCSD if mf.mol.spin else cc.CCSD)(mf).density_fit(auxbasis=auxbasis)
        engine.conv_tol, engine.conv_tol_normt, engine.max_cycle = 1.e-13, 1.e-11, 240
        engine.kernel()
        if not engine.converged:
            raise RuntimeError('Canonical CCSD did not converge')
    energy = float(mf.e_tot+engine.e_corr+singles)
    if triples:
        t = float(engine.ccsd_t())
        return np.array([energy+t, t])
    return energy


def perturbation(mol, mode, seed=1701):
    """Return V, its explicit nuclear derivative and an optional field axis."""
    if mode == 'electric':
        axis = np.array([.31, -.47, .826])
        axis /= np.linalg.norm(axis)
        with mol.with_common_orig(np.zeros(3)):
            r = mol.intor('int1e_r', comp=3)
        return np.einsum('x,xij->ij', axis, r), -mol.atom_charges() @ mol.atom_coords() @ axis, axis
    rng = np.random.default_rng(seed)

    def offdiag():
        a = rng.normal(size=(mol.nao, mol.nao))
        a += a.T
        np.fill_diagonal(a, 0.)
        return a/np.linalg.norm(a)

    if mode == 'ao':
        return offdiag(), 0., None
    if mode == 'spin' and mol.spin:
        return np.stack([offdiag(), offdiag()]), 0., None
    raise ValueError('Expected electric, ao, or spin (open shells only)')


def energies(parent, targets):
    s = solver(parent)
    table = s.fragment_plan.pair_terms
    ref = getattr(s, 'e_ref', s.mf.e_tot)
    result = []
    for term, pair in targets:
        if term == 'reference':
            value = ref
        elif term == 'total':
            value = parent.e['tot']
        elif term == 'correlation':
            value = parent.e['tot']-ref
        elif term == 'singles':
            value = parent.e['singles']
        else:
            matrix = sum(table.values()) if term == 'pairs' else table[term]
            value = matrix.sum() if pair is None else matrix[tuple(sorted(pair))]
        result.append(value)
    return np.array(result)


def derivatives(parent, opts, mode, steps, targets, *, full=False, **settings):
    """All signs, several steps and several targets share the same SCF work."""
    s = solver(parent)
    branch = rhf.topology(s)
    v, nuclear, axis = perturbation(s.mol, mode)
    nuc = np.array([nuclear if t in ('total', 'reference') else 0. for t, _ in targets])
    for h in steps:
        rows = []
        for sign in (1, -1):
            trial = solve(s.mol, opts, potential=sign*h*v, previous=s, **settings)
            topology = rhf.topology(solver(trial))
            if topology != branch:
                changed = [key for key in branch if topology[key] != branch[key]]
                raise RuntimeError(f'{mode} at {sign*h} changed {changed}')
            values = energies(trial, targets)+sign*h*nuc
            if full:
                e = canonical(trial, settings['level'], opts['auxbasis'])
                values = np.append(values, e+sign*h*nuclear)
            rows.append(values)
        slope = (rows[0]-rows[1])/(2*h)
        yield h, -slope if axis is not None else slope


def check(case, kind, level, driver, modes, steps, *, components=False, singles=False):
    mol, opts = problem(case, kind, level)
    settings = dict(kind=kind, level=level, driver=driver, singles=singles)
    parent = solve(mol, opts, **settings)
    s = solver(parent)
    plan = s.fragment_plan
    targets = [('total', None)]
    if components:
        targets += [('reference', None), ('correlation', None), ('pairs', None)]
        targets += [(term, None) for term in plan.pair_terms]
        targets += [('pairs', p) for p in combinations_with_replacement(range(plan.nfrag), 2)]
        if 'singles' in parent.e:
            targets += [('singles', None)]
    gpu = driver == 'gpu'
    local = dict(backend='cupy' if gpu else 'numpy', ri_backend=driver)
    density = [dlpno_field.kernel(parent, term=t, pair=p, **local) for t, p in targets]
    dense = dlpno_field.kernel(parent, integral_backend='dense')
    report = dict(case=case, **settings, energy=parent.e['tot'], targets=targets,
                  dipole=density[0].dipole().tolist(), ncore=s.ncore if mol.spin else s.orb.ncore,
                  dm=density[0].dm.tolist(), comparisons={},
                  electron_error=float(max(np.max(abs(d.diagnostics['electron_error'])) for d in density)),
                  local_error=float(np.max(abs(density[0].dm-dense.dm))))
    if components:
        ref, corr, pairs = (d.dm for d in density[1:4])
        total = density[0].dm
        ledger = sum(d.dm for d in density if d.pair is not None)
        terms = sum(d.dm for d in density if d.term in plan.pair_terms)
        single = density[-1].dm if 'singles' in parent.e else 0.
        report['closure'] = dict(total=float(np.max(abs(total-ref-corr))),
                                 correlation=float(np.max(abs(corr-pairs-single))),
                                 by_pair=float(np.max(abs(ledger-pairs))),
                                 by_term=float(np.max(abs(terms-pairs))))
    if case == 'full':
        report['canonical_energy'] = canonical(parent, level, opts['auxbasis'])
    for mode in modes:
        v, _, axis = perturbation(mol, mode)
        exact = np.array([d.dipole() @ axis if axis is not None
                          else d.contract(v, spin=mode == 'spin') for d in density])
        if case == 'full':
            exact = np.append(exact, exact[0])
        rows = [dict(step=h, slopes=fd.tolist(), errors=(fd-exact).tolist())
                for h, fd in derivatives(parent, opts, mode, steps, targets, full=case == 'full',
                                         **settings)]
        report['comparisons'][mode] = dict(analytic=exact.tolist(), differences=rows)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=('mixed', 'frozen', 'early', 'triplet', 'full', 'charged', 'all-hf'))
    parser.add_argument('--kind', choices=('rhf', 'rohf', 'qro'), default='rhf')
    parser.add_argument('--level', choices=('mp2', 'ccsd'), default='ccsd')
    parser.add_argument('--driver', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--modes', nargs='+', choices=('electric', 'ao', 'spin'), default=['electric', 'ao'])
    parser.add_argument('--steps', nargs='+', type=float, default=[2.e-4, 1.e-4, 5.e-5])
    parser.add_argument('--components', action='store_true')
    parser.add_argument('--singles', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.singles and (args.driver != 'gpu' or args.level != 'mp2' or args.kind == 'rhf'):
        parser.error('--singles requires the open-shell DLPNO_MP2 GPU parent')
    if not all(x > 0. and np.isfinite(x) for x in args.steps):
        parser.error('Each field step must be positive and finite')
    report = check(args.case, args.kind, args.level, args.driver, args.modes, args.steps,
                   components=args.components, singles=args.singles)
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(text+'\n')
    print(text)


if __name__ == '__main__':
    main()
