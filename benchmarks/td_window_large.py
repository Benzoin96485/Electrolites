"""Force the automatic large-space route on two actual molecules."""
import argparse

import numpy as np
from pyscf import gto, scf

from electrolites import cis_d
from electrolites._population import host
from benchmarks.td_windows import WATER
from benchmarks.td_window_fci import NH2


def _select(nocc, nmo):
    # Deliberately interleave orbitals within each list. Leave out two
    # core orbitals, one low virtual and two high virtuals.
    o = list(range(2, nocc))
    v = [a for a in range(nocc, nmo-2) if a != nocc+2]
    return o[::2]+o[1::2], v[1::2]+v[::2]


def problem(uhf, gpu):
    cluster = (NH2.replace('; ', '\n') if uhf else WATER)
    cluster += '\nO .2 .2 2.8\nH -.7 .2 3.25\nH .3 .6 3.8'
    mol = gto.M(atom=cluster, spin=int(uhf), verbose=0,
                basis='def2-svp' if uhf else 'def2-tzvp')
    mf = scf.UHF(mol) if uhf else scf.RHF(mol)
    mf.set(max_cycle=150, conv_tol=1e-11, conv_tol_grad=1e-8, direct_scf_tol=1e-13)
    mf.kernel()
    if gpu and mf.converged:
        # Compare the two response algorithms on the same SCF branch.
        # A gas-phase UHF dimer is sensitive to the initial determinant.
        dm = mf.make_rdm1()
        e_ref = mf.e_tot
        mf = mf.to_gpu()
        mf.set(conv_tol=1e-10, conv_tol_grad=1e-7).kernel(dm0=dm)
        if abs(mf.e_tot-e_ref) > 1e-8:
            raise RuntimeError('the device reference changed SCF solution')
    if not mf.converged:
        raise RuntimeError('reference did not converge')
    o, v = zip(*(_select(n, mol.nao) for n in mol.nelec))
    opts = dict(occupied=o if uhf else o[0], virtual=v if uhf else v[0])
    size = sum(len(i)*len(a) for i, a in zip(o, v)) // (1 if uhf else 2)
    print('NH2.H2O' if uhf else '(H2O)2', mol.basis, size, 'configurations')
    assert size > 512
    return mf, opts


def compare(uhf=False, gpu=False, full=False):
    mf, opts = problem(uhf, gpu)
    td = (mf.TDHF() if full else mf.TDA()).set(nstates=4, conv_tol=1e-9, max_cycle=150)
    trial = cis_d.solve_window(td, **opts)
    assert trial.solver_used == 'iterative'
    dense = cis_d.solve_window(td, **opts, solver='dense')
    err = abs(trial.e-dense.e).max()
    print('TDHF' if full else 'CIS', trial.e, 'max eigenvalue difference', err)
    np.testing.assert_allclose(trial.e, dense.e, rtol=0, atol=2.e-9)

    def pack(v):
        return np.concatenate([host(a).ravel() for a in (v if uhf else [v])])

    z = np.array([np.r_[pack(x), pack(y)] if full else pack(x) for x, y in trial.xy])
    r = host(trial.gen_vind()[0](z))-trial.e[:, None]*z
    print('max residual norm', np.linalg.norm(r, axis=1).max())
    assert np.linalg.norm(r, axis=1).max() < 1.01e-9
    if not full:
        a, b = [cis_d.analyze(s, auxbasis='def2-svp-ri') for s in (trial, dense)]
        diff = abs(a['components']-b['components']).max()
        print('max unscaled component difference', diff)
        assert diff < 2e-8


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--uhf', action='store_true')
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--full', action='store_true')
    args = p.parse_args()
    if args.gpu:
        import electrolites
        electrolites.patch('fastj', 'fastk', 'fastjk')
    compare(**vars(args))
