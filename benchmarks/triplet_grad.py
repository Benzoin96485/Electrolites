"""Closed-shell triplet gradients against ORCA 7 and displaced energies."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from pyscf import dft, gto, scf

from electrolites import excited_population, soc_td, triplet_grad
from electrolites._population import array_module, host

DATA = json.loads(Path(__file__).with_name('data').joinpath('triplet_orca7.json').read_text())
CASES = DATA['cases']


def molecule(name):
    atoms = CASES[name]['input'].split('* xyz ')[1].splitlines()[1:-1]
    return gto.M(atom=';'.join(atoms), basis='def2-svp', verbose=0)


def _polish(mf, tol=2e-13):
    """Reduce orbital noise before differencing nonvariational TD energies."""
    from pyscf.lib.diis import DIIS
    diis = DIIS()
    xp = array_module(mf.mo_coeff)
    s = xp.asarray(mf.get_ovlp())
    h = xp.asarray(mf.get_hcore())
    # Keep the SCF orthogonal space fixed. GPU4PySCF normally solves
    # the projected Hermitian problem and can drop dependent directions.
    # The UHF GPU eigensolver uses one common orthogonalizer for both spins.
    c = mf.mo_coeff
    eig_args = {} if xp is np else {'x': c if c.ndim == 2 else c[0]}
    for _ in range(25):
        d = mf.make_rdm1()
        vhf = mf.get_veff(mf.mol, d)
        f = h + vhf
        if getattr(vhf, 'v_solvent', None) is not None:
            # PySCF tags the reaction field separately from the direct SCF potential.
            f = f + vhf.v_solvent
        if getattr(vhf, 'v_pressure', None) is not None:
            f = f + vhf.v_pressure
        r = f @ d @ s
        r = r-r.swapaxes(-1, -2)
        if float(abs(r).max()) < tol:
            mf.e_tot = mf.energy_tot(dm=d, h1e=h, vhf=vhf)
            mf.mo_energy, mf.mo_coeff = mf.eig(f, s, **eig_args)
            return
        # Scale the commutator to keep the late DIIS history independent.
        trial = diis.update(host(f), xerr=host(r)*1e9)
        mf.mo_energy, mf.mo_coeff = mf.eig(xp.asarray(trial), s, **eig_args)
    raise RuntimeError('SCF residual too large for finite differences')


def solve_response(td, tda, *, dense=False, lindep=1e-16):
    """Solve a small control. Recover a failed iterative subspace on the same device."""
    mf = td._scf
    xp = array_module(mf.mo_coeff)
    if not dense:
        td.set(conv_tol=1e-9, lindep=1e-22 if xp is not np else lindep, max_cycle=150)
        try:
            td.run()
            if len(td.e) == td.nstates and host(td.converged).all():
                td.solver_used = 'iterative'
                return td
        except np.linalg.LinAlgError:
            # PySCF's reduced TD metric can lose positive definiteness.
            # The full solve checks stability and both response equations.
            if xp is not np:
                raise
    _, occ, o = soc_td._reference(mf)
    soc_td._dense(td, o, len(occ)-o, tda, td.nstates, xp, 1e-9)
    td.solver_used = 'dense'
    return td


def solve(mol, xc, tda, gpu=False, level=3, perturbation=None, dense=None, polish=False,
          singlet=False):
    hf = xc == 'rhf'
    mf = scf.RHF(mol) if hf else dft.RKS(mol, xc=xc)
    if not hf:
        mf.grids.level = level
        mf.small_rho_cutoff = 0
    if gpu:
        mf = mf.to_gpu()
        from gpu4pyscf import tdscf
    else:
        from pyscf import tdscf
    if perturbation is not None:
        h = mf.get_hcore()
        h = h + array_module(h).asarray(perturbation)
        mf.get_hcore = lambda *args: h
    mf.run(conv_tol=1e-11, conv_tol_grad=1e-8, max_cycle=150)
    _, occ, o = soc_td._reference(mf)
    if polish:
        _polish(mf)
    v = len(occ)-o
    td = mf.TDA() if tda else mf.TDHF() if hf else tdscf.rks.TDDFT(mf)
    td.singlet, td.nstates = singlet, min(4, o*v)
    return solve_response(td, tda, dense=hf if dense is None else dense)


def dipole(mol, density):
    """Total dipole in e bohr at the coordinate origin."""
    electronic = np.einsum('ij,xij->x', host(density), mol.intor_symmetric('int1e_r', comp=3))
    return mol.atom_charges() @ mol.atom_coords() - electronic


def singlet_density(name, gpu=False, level=3):
    _, xc, approx = name.split('-')
    td = solve(molecule(name), xc, approx == 'tda', gpu, level, singlet=True)
    r = excited_population.densities(td, relaxed=True)
    mu = dipole(td.mol, r['relaxed'].sum(axis=0))
    err = abs(mu-DATA['singlets'][name]['relaxed_dipole']).max()
    return dict(name=name, backend=r['backend'], solver=td.solver_used,
                root_residual=r['root_residual'], orbital_residual=r['orbital_residual'],
                dipole=mu.tolist(), errors=dict(dipole=float(err)))


def run(name, gpu=False, level=3, repeats=1):
    ref = CASES[name]
    state = ref['state']
    _, xc, approx = name.split('-')
    start = perf_counter()
    td = solve(molecule(name), xc, approx == 'tda', gpu, level)
    scf_td = perf_counter()-start
    for i in range(repeats):
        start = perf_counter()
        r = triplet_grad.analyze(td, state)
        elapsed = perf_counter()-start
        g = r['gradient']
        assert r['backend'] == ('gpu' if gpu else 'cpu')
        errors = dict(scf=abs(float(td._scf.e_tot)-ref['scf_energy']),
                      excitation=abs(r['excitation']-ref['excitation']),
                      gradient=float(abs(g-ref['gradient']).max()),
                      translation=float(abs(g.sum(axis=0)).max()),
                      dipole=float(abs(dipole(td.mol, r['density'])-ref['relaxed_dipole']).max()))
        row = dict(name=name, rep=i, backend=r['backend'], state=state,
                   solver=td.solver_used, scf_td_s=scf_td, gradient_s=elapsed,
                   orbital_residual=r['orbital_residual'], root_residual=r['root_residual'],
                   errors=errors, gradient=g.tolist())
        print('RESULT', json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--fast-jk', action='store_true')
    parser.add_argument('--singlet-density', action='store_true')
    parser.add_argument('--level', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('names', nargs='*')
    args = parser.parse_args()
    if args.gpu:
        import electrolites
        electrolites.patch('fasttdejk')
        if args.fast_jk:
            electrolites.patch('fastj', 'fastk', 'fastjk')
    if args.singlet_density:
        for name in args.names or DATA['singlets']:
            print('RESULT', json.dumps(singlet_density(name, args.gpu, args.level)), flush=True)
    else:
        for name in args.names or CASES:
            run(name, args.gpu, args.level, args.repeats)
